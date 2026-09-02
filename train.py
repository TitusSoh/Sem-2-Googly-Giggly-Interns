"""
train.py — the training loop.

Usage:
    python train.py --preset tiny            # sanity-check on CPU or small GPU
    python train.py --preset gpu_3060
    python train.py --preset gpu_4090

Presets are starting points, not gospel — watch val loss and adjust.
"""

import argparse
import math
import os
import time
import numpy as np
import torch

from model import GPT, GPTConfig
from bpe_tokenizer import BPETokenizer

# ---- GPU-tier presets (roadmap Month 3 guidance) --------------------------
PRESETS = {
    # tiny: fast smoke test, works on CPU, proves the pipeline is correct
    "tiny": dict(n_layer=4, n_head=4, n_embd=128, block_size=64,
                 batch_size=16, grad_accum_steps=1, max_iters=300,
                 lr=6e-4, warmup_iters=20),
    # CPU-friendly, sized for the expanded supervisor-dialogue dataset
    # (~1600+ examples) — more iters than before since there's more to learn
    "dialogue_cpu": dict(n_layer=4, n_head=4, n_embd=192, block_size=128,
                          batch_size=16, grad_accum_steps=1, max_iters=3000,
                          lr=5e-4, warmup_iters=150),
    # for RTX 3060 / 3070-class GPUs — target ~10-40M params
    "gpu_3060": dict(n_layer=6, n_head=6, n_embd=384, block_size=256,
                      batch_size=32, grad_accum_steps=2, max_iters=20000,
                      lr=3e-4, warmup_iters=200),
    # RTX 4070 (12GB VRAM, Ada Lovelace) — bigger model, bigger batch, bf16.
    # ~26M params at these dims; iterations will be very fast (seconds, not
    # minutes) so max_iters is set high — with only ~1600 examples right now
    # this will converge and start memorizing well before 8000 iters, so
    # watch val loss and stop/checkpoint-pick based on that, not iter count.
    "gpu_4070": dict(n_layer=8, n_head=8, n_embd=512, block_size=384,
                      batch_size=64, grad_accum_steps=1, max_iters=8000,
                      lr=3e-4, warmup_iters=300),
    # for RTX 4080/4090-class GPUs — target ~60-150M params
    "gpu_4090": dict(n_layer=12, n_head=12, n_embd=768, block_size=512,
                      batch_size=32, grad_accum_steps=4, max_iters=40000,
                      lr=3e-4, warmup_iters=500),
}


def get_batch(data, block_size, batch_size, device):
    assert len(data) > block_size, (
        f"dataset has only {len(data)} tokens but block_size is {block_size} — "
        f"add more training text or lower block_size."
    )
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    if device == "cuda":
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


def get_lr(it, warmup_iters, max_iters, max_lr):
    min_lr = max_lr / 10
    if it < warmup_iters:
        return max_lr * (it + 1) / warmup_iters
    if it > max_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def estimate_loss(model, data_dict, block_size, batch_size, device, eval_iters=50):
    out = {}
    model.eval()
    for split, data in data_dict.items():
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", type=str, default="tiny", choices=list(PRESETS.keys()))
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=str, default="checkpoints")
    parser.add_argument("--eval_interval", type=int, default=100)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--sample_interval", type=int, default=200)
    parser.add_argument("--resume", action="store_true", help="resume from out_dir/ckpt.pt")
    parser.add_argument("--max_iters", type=int, default=None,
                         help="override the preset's max_iters (useful for quick smoke tests)")
    parser.add_argument("--compile", action="store_true", default=None,
                         help="use torch.compile for a speed boost on modern GPUs (default: on for CUDA)")
    parser.add_argument("--no_compile", action="store_false", dest="compile",
                         help="disable torch.compile (useful if you hit a compile error)")
    args = parser.parse_args()

    cfg = dict(PRESETS[args.preset])  # copy so we can override without mutating the preset table
    if args.max_iters is not None:
        cfg["max_iters"] = args.max_iters
    os.makedirs(args.out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_type = device
    print(f"device: {device} | preset: {args.preset}")

    # ---- data ----
    tokenizer = BPETokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))
    train_data = np.memmap(os.path.join(args.data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(args.data_dir, "val.bin"), dtype=np.uint16, mode="r")
    data_dict = {"train": train_data, "val": val_data}
    print(f"train tokens: {len(train_data):,} | val tokens: {len(val_data):,} | "
          f"vocab size: {tokenizer.vocab_size}")

    # ---- model ----
    model_cfg = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=cfg["block_size"],
        n_layer=cfg["n_layer"],
        n_head=cfg["n_head"],
        n_embd=cfg["n_embd"],
        dropout=0.1,
    )
    model = GPT(model_cfg).to(device)

    # torch.compile gives a real speedup on Ada Lovelace (4070/4080/4090) GPUs
    # once past the initial compile overhead. Off by default on CPU.
    use_compile = args.compile if args.compile is not None else (device == "cuda")
    if use_compile:
        try:
            model = torch.compile(model)
            print("torch.compile enabled")
        except Exception as e:
            print(f"torch.compile failed ({e}), continuing without it")

    optimizer = model.configure_optimizer(
        weight_decay=0.1, learning_rate=cfg["lr"], betas=(0.9, 0.95), device_type=device_type
    )

    start_iter = 0
    best_val_loss = float("inf")
    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")
    # torch.compile wraps the model, so state_dict keys need unwrapping to
    # stay compatible with generate.py/chat.py, which load into a plain
    # (uncompiled) GPT instance.
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    if args.resume and os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_iter = checkpoint["iter"] + 1
        best_val_loss = checkpoint["best_val_loss"]
        print(f"resumed from {ckpt_path} at iter {start_iter}")
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

    # ---- training loop ----
    t0 = time.time()
    for it in range(start_iter, cfg["max_iters"] + 1):
        lr = get_lr(it, cfg["warmup_iters"], cfg["max_iters"], cfg["lr"])
        for g in optimizer.param_groups:
            g["lr"] = lr

        if it % args.eval_interval == 0:
            losses = estimate_loss(model, data_dict, cfg["block_size"], cfg["batch_size"], device)
            dt = time.time() - t0
            print(f"iter {it}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}, "
                  f"lr {lr:.2e}, elapsed {dt:.1f}s")
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                torch.save({
                    "model": raw_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "model_cfg": model_cfg,
                    "iter": it,
                    "best_val_loss": best_val_loss,
                }, ckpt_path)

        if it % args.sample_interval == 0 and it > 0:
            model.eval()
            context = torch.zeros((1, 1), dtype=torch.long, device=device)
            out_ids = model.generate(context, max_new_tokens=100, temperature=0.9, top_k=50)[0].tolist()
            print("  sample:", repr(tokenizer.decode(out_ids)[:200]))
            model.train()

        optimizer.zero_grad(set_to_none=True)
        for micro_step in range(cfg["grad_accum_steps"]):
            x, y = get_batch(train_data, cfg["block_size"], cfg["batch_size"], device)
            with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(x, y)
                loss = loss / cfg["grad_accum_steps"]
            scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if it % args.log_interval == 0:
            print(f"  iter {it}: loss {loss.item() * cfg['grad_accum_steps']:.4f}")

    print("training complete.")


if __name__ == "__main__":
    main()
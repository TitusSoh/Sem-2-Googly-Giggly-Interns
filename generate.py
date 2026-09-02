"""
generate.py — sample text from a trained checkpoint.

Usage:
    python generate.py --prompt "The bus supervisor said:" --max_new_tokens 100
"""

import argparse
import os
import torch

from model import GPT
from bpe_tokenizer import BPETokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/ckpt.pt")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--max_new_tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = BPETokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))
    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = GPT(checkpoint["model_cfg"])
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()

    if args.prompt:
        ids = tokenizer.encode(args.prompt)
        idx = torch.tensor([ids], dtype=torch.long, device=device)
    else:
        idx = torch.zeros((1, 1), dtype=torch.long, device=device)

    with torch.no_grad():
        out = model.generate(idx, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()

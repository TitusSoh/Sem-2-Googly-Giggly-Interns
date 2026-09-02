"""
prepare_data.py — turn a raw text file into tokenized train/val .bin files.

Usage:
    python prepare_data.py --input data/sample.txt --vocab_size 4096

Swap data/sample.txt for your own corpus later (e.g. your synthetic
game-supervisor dialogue dataset from Month 2 of the roadmap) — everything
else stays the same.
"""

import argparse
import os
import numpy as np
from bpe_tokenizer import BPETokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/sample.txt")
    parser.add_argument("--out_dir", type=str, default="data")
    parser.add_argument("--vocab_size", type=int, default=4096)
    parser.add_argument("--val_fraction", type=float, default=0.1)
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        text = f.read()
    print(f"loaded {len(text):,} characters from {args.input}")

    # train BPE on the text with the special token markers stripped out,
    # so "<|endoftext|>" doesn't get chopped into ordinary BPE merges
    special_marker = "<|endoftext|>"
    text_for_training = text.replace(special_marker, "")

    tokenizer = BPETokenizer()
    tokenizer.train(text_for_training, vocab_size=args.vocab_size)
    tokenizer.add_special_tokens([special_marker])

    ids = tokenizer.encode(text)
    print(f"encoded to {len(ids):,} tokens (compression ratio vs bytes: "
          f"{len(text.encode('utf-8')) / len(ids):.2f}x)")

    n = len(ids)
    split = int(n * (1 - args.val_fraction))
    train_ids = ids[:split]
    val_ids = ids[split:]

    dtype = np.uint16 if tokenizer.vocab_size < 65536 else np.uint32
    os.makedirs(args.out_dir, exist_ok=True)
    np.array(train_ids, dtype=dtype).tofile(os.path.join(args.out_dir, "train.bin"))
    np.array(val_ids, dtype=dtype).tofile(os.path.join(args.out_dir, "val.bin"))
    tokenizer.save(os.path.join(args.out_dir, "tokenizer.json"))

    print(f"train: {len(train_ids):,} tokens | val: {len(val_ids):,} tokens")
    print(f"wrote train.bin, val.bin, tokenizer.json to {args.out_dir}/")


if __name__ == "__main__":
    main()

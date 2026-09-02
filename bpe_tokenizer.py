"""
bpe_tokenizer.py — a byte-level BPE tokenizer, written from scratch.

Same core idea as GPT-2's tokenizer (and Karpathy's minbpe): start from raw
UTF-8 bytes (256 possible tokens), then repeatedly merge the most frequent
adjacent pair of tokens into a new token, until you hit the target vocab size.

Byte-level means it can encode ANY text (any language, emoji, code) without
ever hitting an "unknown token" — worst case it falls back to raw bytes.

Kept deliberately small vocab (default 4k-8k) since your domain (game
supervisor dialogue) is narrow — no need for GPT-2's 50k vocab.
"""

import json
import regex as re
from collections import Counter


# Same pretokenization pattern GPT-2 uses: split text into chunks (words,
# punctuation, whitespace runs) BEFORE BPE merging, so merges never cross
# word boundaries in weird ways. This is a simplified version of it.
_SPLIT_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


def _get_pair_counts(token_lists):
    counts = Counter()
    for tokens in token_lists:
        for a, b in zip(tokens, tokens[1:]):
            counts[(a, b)] += 1
    return counts


def _merge(tokens, pair, new_id):
    out = []
    i = 0
    while i < len(tokens):
        if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self):
        self.merges = {}          # (id1, id2) -> new_id
        self.vocab = {i: bytes([i]) for i in range(256)}  # id -> bytes
        self.special_tokens = {}  # str -> id, e.g. {"<|endoftext|>": 8000}

    def train(self, text: str, vocab_size: int, verbose: bool = True):
        assert vocab_size >= 256
        num_merges = vocab_size - 256

        chunks = re.findall(_SPLIT_PATTERN, text)
        token_lists = [list(chunk.encode("utf-8")) for chunk in chunks]

        merges = {}
        vocab = {i: bytes([i]) for i in range(256)}

        for i in range(num_merges):
            pair_counts = _get_pair_counts(token_lists)
            if not pair_counts:
                break
            best_pair = max(pair_counts, key=pair_counts.get)
            new_id = 256 + i
            token_lists = [_merge(tl, best_pair, new_id) for tl in token_lists]
            merges[best_pair] = new_id
            vocab[new_id] = vocab[best_pair[0]] + vocab[best_pair[1]]
            if verbose and (i + 1) % 200 == 0:
                print(f"  merge {i+1}/{num_merges}: {best_pair} -> {new_id} "
                      f"({pair_counts[best_pair]} occurrences)")

        self.merges = merges
        self.vocab = vocab
        if verbose:
            print(f"BPE training done. Final vocab size: {len(self.vocab)}")

    def add_special_tokens(self, tokens: list[str]):
        """Register special tokens (e.g. <|endoftext|>, <|supervisor|>) after training."""
        next_id = max(self.vocab.keys()) + 1
        for tok in tokens:
            if tok not in self.special_tokens:
                self.special_tokens[tok] = next_id
                self.vocab[next_id] = tok.encode("utf-8")
                next_id += 1

    def encode(self, text: str) -> list[int]:
        # first, split off any special tokens verbatim
        if self.special_tokens:
            pattern = "(" + "|".join(re.escape(t) for t in self.special_tokens) + ")"
            parts = re.split(pattern, text)
        else:
            parts = [text]

        ids = []
        for part in parts:
            if part in self.special_tokens:
                ids.append(self.special_tokens[part])
                continue
            for chunk in re.findall(_SPLIT_PATTERN, part):
                tokens = list(chunk.encode("utf-8"))
                while len(tokens) >= 2:
                    pair_counts = _get_pair_counts([tokens])
                    # merge the pair that was learned EARLIEST in training (lowest new_id)
                    candidate = min(
                        (p for p in pair_counts if p in self.merges),
                        key=lambda p: self.merges[p],
                        default=None,
                    )
                    if candidate is None:
                        break
                    tokens = _merge(tokens, candidate, self.merges[candidate])
                ids.extend(tokens)
        return ids

    def decode(self, ids: list[int]) -> str:
        id_to_special = {v: k for k, v in self.special_tokens.items()}
        parts = []
        byte_buffer = b""
        for i in ids:
            if i in id_to_special:
                if byte_buffer:
                    parts.append(byte_buffer.decode("utf-8", errors="replace"))
                    byte_buffer = b""
                parts.append(id_to_special[i])
            else:
                byte_buffer += self.vocab.get(i, b"")
        if byte_buffer:
            parts.append(byte_buffer.decode("utf-8", errors="replace"))
        return "".join(parts)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def save(self, path: str):
        data = {
            "merges": [[list(k), v] for k, v in self.merges.items()],
            "special_tokens": self.special_tokens,
        }
        with open(path, "w") as f:
            json.dump(data, f)
        print(f"tokenizer saved to {path}")

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        tok = cls()
        with open(path) as f:
            data = json.load(f)
        tok.merges = {tuple(k): v for k, v in data["merges"]}
        tok.special_tokens = data["special_tokens"]
        vocab = {i: bytes([i]) for i in range(256)}
        # rebuild vocab bytes in merge order
        for (a, b), new_id in sorted(tok.merges.items(), key=lambda kv: kv[1]):
            vocab[new_id] = vocab[a] + vocab[b]
        for name, idx in tok.special_tokens.items():
            vocab[idx] = name.encode("utf-8")
        tok.vocab = vocab
        return tok

"""
chat.py — talk to your trained supervisor model interactively in the terminal.

Usage:
    python chat.py

Type a message like "I don't know how to go over there" and press Enter.
Type "quit" or "exit" to stop.
"""

import argparse
import os
import torch

from model import GPT
from bpe_tokenizer import BPETokenizer

STOP_MARKER = "<|endoftext|>"

# If generation degenerates (repeats the state-line format, comes back empty,
# or is suspiciously short/garbled), fall back to this instead of showing
# broken text. This is a code-level safety net — the real fix is always
# adding more training coverage for whatever tripped it up, but a graceful
# fallback matters for anything players will actually see.
FALLBACK_RESPONSE = "Let's try that differently — could you tell me what you're stuck on?"


def _looks_malformed(text: str) -> bool:
    if not text or len(text) < 3:
        return True
    if "Game:" in text or "Step:" in text or "Player:" in text:
        return True
    # crude repetition check: same word 3+ times in a row usually means the
    # model got stuck in a loop rather than saying something meaningful
    words = text.split()
    for i in range(len(words) - 2):
        if words[i] == words[i + 1] == words[i + 2]:
            return True
    return False


def generate_response(model, tokenizer, prompt, device, max_new_tokens=80, temperature=0.7, top_k=40):
    ids = tokenizer.encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    with torch.no_grad():
        out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k)

    full_text = tokenizer.decode(out[0].tolist())
    # only the newly generated part, after our prompt
    new_text = full_text[len(prompt):]

    # stop at the first turn boundary — the explicit end marker, or the model
    # starting to hallucinate a new "Player:"/"Zeb:" line (both indicate it's
    # rambled into what it thinks is the next turn)
    for stop_seq in [STOP_MARKER, "\nPlayer:", "\nZeb:"]:
        if stop_seq in new_text:
            new_text = new_text.split(stop_seq)[0]

    new_text = new_text.strip()
    if _looks_malformed(new_text):
        return FALLBACK_RESPONSE
    return new_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/ckpt.pt")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--max_new_tokens", type=int, default=80)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = BPETokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))
    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = GPT(checkpoint["model_cfg"])
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()

    print("Supervisor chat ready.")
    print("First, set the game state (this is what your game engine will send automatically later).")
    game = input("  Game (e.g. bus / hotel): ").strip() or "bus"
    step = input("  Current step (e.g. seats / windows / floor): ").strip() or "seats"
    state_line = f"Game: {game} | Step: {step}"
    print(f"\nState set: {state_line}")
    print("Type a message, or 'quit' to exit. Type 'state' to change game/step.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("bye!")
            break
        if user_input.lower() == "state":
            game = input("  Game: ").strip() or game
            step = input("  Step: ").strip() or step
            state_line = f"Game: {game} | Step: {step}"
            print(f"State set: {state_line}\n")
            continue

        prompt = f"{state_line}\nPlayer: {user_input}\nZeb:"
        response = generate_response(
            model, tokenizer, prompt, device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(f"Zeb: {response}\n")


if __name__ == "__main__":
    main()
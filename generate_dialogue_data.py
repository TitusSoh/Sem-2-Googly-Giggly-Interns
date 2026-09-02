"""
generate_dialogue_data.py — builds a synthetic Player/Zeb dialogue dataset
by combining scenario templates across your minigames.

This is a template-based stand-in for "Month 2: use a large model API to
bulk-generate the dataset." It gets you a real, working demo NOW. When
you're ready to scale up, replace/extend this with actual API calls to a
large model (Claude, GPT, etc.) asking it to generate thousands more
varied examples in this exact "Player: ... / Zeb: ..." format — the
training pipeline downstream doesn't care where the text came from.

Output format (one example per block):
    Player: <what the player typed>
    Zeb: <what the supervisor should say>
    <|endoftext|>

The "<|endoftext|>" marker teaches the model where a turn ends, so at
inference time we can generate until we see it (or a new "Player:" line)
and stop — that's what makes chat.py able to give clean, bounded answers
instead of rambling on forever.
"""

import random

random.seed(42)

# ---- Define your games, their step order, and where each step "is" -------
GAMES = {
    "bus": {
        "steps": ["seats", "windows", "floor", "doors"],
        "directions": {
            "seats": "right at the front of the bus, past the driver's seat",
            "windows": "along both sides — start from the front and work back",
            "floor": "down the aisle, between the rows of seats",
            "doors": "at the very back of the bus, near the emergency exit",
        },
        "task_hint": {
            "seats": "wipe each seat down with the cloth, side to side",
            "windows": "spray the cleaner and wipe in circles until the fingerprints are gone",
            "floor": "sweep first, then pick up any trash you find",
            "doors": "wipe the handles and glass panels",
        },
        "next_step": {"seats": "windows", "windows": "floor", "floor": "doors", "doors": None},
    },
    "hotel": {
        "steps": ["bed", "bathroom", "floor", "wardrobe"],
        "directions": {
            "bed": "straight ahead as you walk in, against the far wall",
            "bathroom": "through the door on the left side of the room",
            "floor": "just vacuum wherever you've already walked",
            "wardrobe": "the tall cabinet next to the window",
        },
        "task_hint": {
            "bed": "smooth out the sheets, then fluff the pillows",
            "bathroom": "wipe the mirror and sink, then check the towels",
            "floor": "run the vacuum in straight, even lines",
            "wardrobe": "make sure the hangers are straight and the door is closed",
        },
        "next_step": {"bed": "bathroom", "bathroom": "floor", "floor": "wardrobe", "wardrobe": None},
    },
    # A third minigame — added specifically to prove the template system
    # generalizes to a new activity without touching any other code.
    "table": {
        "steps": ["plates", "surface", "chairs"],
        "directions": {
            "plates": "still on the table where the last customer sat",
            "surface": "the tabletop itself, once the plates are cleared",
            "chairs": "tucked in around the table",
        },
        "task_hint": {
            "plates": "stack the plates and carry them to the tray",
            "surface": "wipe the whole surface down in one direction",
            "chairs": "push each chair back in neatly under the table",
        },
        "next_step": {"plates": "surface", "surface": "chairs", "chairs": None},
    },
}

# ---- Player utterance templates, grouped by intent -----------------------
LOST_TEMPLATES = [
    "I don't know how to go over there",
    "I don't know where to go",
    "Where do I go now?",
    "I'm lost, help",
    "I can't find the {loc}",
    "How do I get to the {loc}?",
    "Which way is the {loc}?",
    "I have no idea where the {loc} is",
    "Can you point me to the {loc}?",
    "where's the {loc} at",
    "cant find the {loc}",
    "im lost",
    "help me find the {loc}",
]

STUCK_ON_TASK_TEMPLATES = [
    "I don't know how to clean this",
    "What do I do here?",
    "I don't know how to do the {loc}",
    "How do I clean the {loc}?",
    "I'm not sure what to do with the {loc}",
    "how do i clean the {loc}",
    "not sure what to do here",
    "what am i supposed to do with this",
]

WHATS_NEXT_TEMPLATES = [
    "What do I do next?",
    "I'm done here, what now?",
    "What's next?",
    "Okay I finished, now what?",
    "I did it",
    "I finished this part",
    "done!",
    "finished",
    "ok whats next",
    "all done here",
]

STUCK_GENERAL_TEMPLATES = [
    "This is hard",
    "I'm stuck",
    "I can't figure this out",
    "This is confusing",
]

# Player says something the model has no specific match for — this is the
# most important category to have GOOD coverage of, because without it the
# model has nothing sensible to fall back on and starts hallucinating.
CONFUSED_TEMPLATES = [
    "huh",
    "what",
    "I don't understand",
    "wait what",
    "I don't get it",
    "can you say that again",
    "can you explain that differently",
    "I'm confused",
    "that doesn't make sense",
    "sorry what do you mean",
    "I don't know what you mean",
    "huh i dont understand",
]

GREETING_TEMPLATES = [
    "hi",
    "hello",
    "hey",
    "hi zeb",
    "are you there",
    "ready",
    "lets go",
    "lets start",
]

# Off-topic: player says something with no relevance to the task at all.
# Without explicit examples of this, the model has no learned way to
# redirect and will confidently make something up — same failure mode as
# the "confused" category, different trigger.
OFF_TOPIC_TEMPLATES = [
    "what's your favorite color",
    "do you like pizza",
    "tell me a joke",
    "what's the weather like",
    "who made you",
    "are you a robot",
    "can we play something else",
]
OFF_TOPIC_RESPONSES = [
    "Ha, let's stay focused for now — I'm happy to chat once we finish this level!",
    "I'll tell you after we're done here. Let's get back to it.",
    "Good question, but let's save that for after the level. Back to work!",
]

ENCOURAGEMENT_RESPONSES = [
    "You've got this — let's take it one step at a time.",
    "No worries, everyone finds this part tricky at first. You're doing fine.",
    "It's okay to slow down. I'm right here to help.",
]


def make_lost_examples():
    examples = []
    for game_name, game in GAMES.items():
        for step in game["steps"]:
            direction = game["directions"][step]
            state = f"Game: {game_name} | Step: {step}"
            for tmpl in LOST_TEMPLATES:
                player = tmpl.format(loc=step)
                zeb = f"No worries — head to the {step}, it's {direction}."
                examples.append((state, player, zeb))
                # a second phrasing variant for extra diversity
                zeb2 = f"Let's go step by step. Look for the {step} — it's {direction}. You'll find it."
                examples.append((state, player, zeb2))
    return examples


def make_task_hint_examples():
    examples = []
    for game_name, game in GAMES.items():
        for step in game["steps"]:
            hint = game["task_hint"][step]
            state = f"Game: {game_name} | Step: {step}"
            for tmpl in STUCK_ON_TASK_TEMPLATES:
                player = tmpl.format(loc=step)
                zeb = f"For the {step}, {hint}."
                examples.append((state, player, zeb))
    return examples


def make_whats_next_examples():
    examples = []
    for game_name, game in GAMES.items():
        for step in game["steps"]:
            nxt = game["next_step"][step]
            state = f"Game: {game_name} | Step: {step}"
            for tmpl in WHATS_NEXT_TEMPLATES:
                if nxt is None:
                    zeb = "That's everything! Great work — level complete."
                else:
                    direction = game["directions"][nxt]
                    zeb = f"Nice work on the {step}. Now head to the {nxt}, it's {direction}."
                examples.append((state, tmpl, zeb))
    return examples


def make_encouragement_examples():
    examples = []
    for game_name, game in GAMES.items():
        for step in game["steps"]:
            state = f"Game: {game_name} | Step: {step}"
            for tmpl in STUCK_GENERAL_TEMPLATES:
                for resp in ENCOURAGEMENT_RESPONSES:
                    examples.append((state, tmpl, resp))
    return examples


def make_confused_examples():
    """The safety-net category: when the player's phrasing doesn't match
    anything specific, re-explain the current step plainly instead of
    letting the model guess. This is the single highest-value category
    to keep expanding as you add more real player phrasings later."""
    examples = []
    for game_name, game in GAMES.items():
        for step in game["steps"]:
            state = f"Game: {game_name} | Step: {step}"
            hint = game["task_hint"][step]
            for tmpl in CONFUSED_TEMPLATES:
                zeb = f"No worries, let me say that another way. Right now you're on the {step} — {hint}."
                examples.append((state, tmpl, zeb))
    return examples


def make_greeting_examples():
    examples = []
    for game_name, game in GAMES.items():
        for step in game["steps"]:
            state = f"Game: {game_name} | Step: {step}"
            hint = game["task_hint"][step]
            for tmpl in GREETING_TEMPLATES:
                zeb = f"Hey! Good to see you. Let's work on the {step} — {hint}."
                examples.append((state, tmpl, zeb))
    return examples


def make_off_topic_examples():
    """Player says something with zero relevance to the task. Without this
    category the model has no learned behavior for it and will hallucinate
    a task-shaped answer to a non-task question."""
    examples = []
    for game_name, game in GAMES.items():
        for step in game["steps"]:
            state = f"Game: {game_name} | Step: {step}"
            for tmpl in OFF_TOPIC_TEMPLATES:
                for resp in OFF_TOPIC_RESPONSES:
                    examples.append((state, tmpl, resp))
    return examples


def make_casual_variants(examples):
    """Cheap data augmentation: duplicate each example with a lowercased,
    de-punctuated version of the player line. Real players type "im stuck"
    far more often than "I'm stuck" — this teaches the model both without
    writing every template twice."""
    augmented = []
    for state, player, zeb in examples:
        augmented.append((state, player, zeb))
        casual = player.lower().replace("'", "").rstrip("?!.")
        if casual != player:
            augmented.append((state, casual, zeb))
    return augmented


def main():
    all_examples = (
        make_lost_examples()
        + make_task_hint_examples()
        + make_whats_next_examples()
        + make_encouragement_examples()
        + make_confused_examples()
        + make_greeting_examples()
        + make_off_topic_examples()
    )
    all_examples = make_casual_variants(all_examples)
    random.shuffle(all_examples)

    lines = []
    for state, player, zeb in all_examples:
        lines.append(f"{state}\nPlayer: {player}\nZeb: {zeb}\n<|endoftext|>\n")

    out_path = "data/supervisor_dialogue.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"generated {len(all_examples)} Player/Zeb examples -> {out_path}")


if __name__ == "__main__":
    main()
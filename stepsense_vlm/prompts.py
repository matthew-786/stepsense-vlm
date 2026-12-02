"""Prompt templates for the VLM cue planner.

Both prompts share the SAME system prompt (cue definitions + priority rule), so the
ablation isolates one variable: whether the model answers directly or first writes a
structured scene description (a lightweight chain-of-thought) before choosing a cue.
"""

from .cues import CUES, CUE_DEFINITIONS

_definitions = "\n".join(f"- {c}: {CUE_DEFINITIONS[c]}" for c in CUES)

SYSTEM_PROMPT = f"""You are the vision module of StepSense, a wearable navigation aid for a blind pedestrian.
The image comes from a camera worn on the user's chest, facing the direction they are walking.
Your job is to choose exactly ONE navigation cue that will be sent to vibration bands on the user's ankles.

Cues:
{_definitions}

If more than one cue applies, use this priority: HAZARD > STOP > VEER_LEFT/VEER_RIGHT > CLEAR.
Obstacles at head or chest height (signs, branches, open truck doors) matter: a white cane cannot detect them.
Be conservative: when unsure whether the path is safe, do not answer CLEAR."""

PROMPTS = {
    # P0: answer only the label. Short output -> lowest latency.
    "direct": (
        "Which cue should StepSense send right now? "
        "Answer with only one word from: " + ", ".join(CUES) + "."
    ),
    # P1: describe the scene in a fixed JSON schema, then decide.
    "json": (
        "Look at the walking path ahead. First list the relevant obstacles, then decide.\n"
        "Respond with JSON only, no other text, using this schema:\n"
        '{"obstacles": [{"name": "<object>", "position": "left|center|right", '
        '"distance": "near|mid|far", "height": "ground|waist|head"}], '
        '"free_side": "left|right|both|none", '
        '"cue": "' + "|".join(CUES) + '", '
        '"reason": "<one short sentence>"}'
    ),
}

MAX_NEW_TOKENS = {"direct": 8, "json": 256}

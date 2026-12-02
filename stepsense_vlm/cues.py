"""StepSense cue vocabulary and haptic patterns.

The cue set mirrors the StepSense senior-design proposal (ECE 481): the chest unit
reduces the scene to ONE action, which is sent over BLE to the two ankle bands.
CLEAR is added so we can measure false alerts (no vibration should happen).
"""

CUES = ["CLEAR", "VEER_LEFT", "VEER_RIGHT", "STOP", "HAZARD"]

# Cues whose omission could injure the user (a miss = predicted CLEAR when truth is one of these).
SAFETY_CRITICAL = {"STOP", "HAZARD"}

# Value used when a model's output cannot be parsed into a cue.
INVALID = "INVALID"

# Fail-safe policy from the StepSense proposal: "silence never means all clear".
# In the live system an unparseable answer is turned into STOP.
FAILSAFE_CUE = "STOP"

CUE_DEFINITIONS = {
    "CLEAR": "the walking path straight ahead is free for the next ~3 meters; no vibration.",
    "VEER_LEFT": "an obstacle is in or next to the path ahead, and there is open walkable space to the LEFT.",
    "VEER_RIGHT": "an obstacle is in or next to the path ahead, and there is open walkable space to the RIGHT.",
    "STOP": "the path ahead is blocked with no safe way around, or an obstacle is very close (under ~1 meter).",
    "HAZARD": "a ground-level drop or tripping hazard is in the path: stairs, a curb, a hole, a bump, or a platform edge.",
}

# What the ankle bands do for each cue (for the demo UI and the slides).
HAPTIC_PATTERNS = {
    "CLEAR": {"left": "off", "right": "off", "text": "No vibration"},
    "VEER_LEFT": {"left": "pulse", "right": "off", "text": "Left band pulses"},
    "VEER_RIGHT": {"left": "off", "right": "pulse", "text": "Right band pulses"},
    "STOP": {"left": "double", "right": "double", "text": "Both bands pulse twice"},
    "HAZARD": {"left": "long", "right": "long", "text": "Both bands buzz long"},
}


def normalize_cue(text: str) -> str:
    """Map loose spellings ("veer left", "Veer-Left") to a canonical cue, else INVALID."""
    if text is None:
        return INVALID
    t = str(text).strip().upper().replace("-", "_").replace(" ", "_")
    if t in CUES:
        return t
    aliases = {
        "LEFT": "VEER_LEFT", "GO_LEFT": "VEER_LEFT", "MOVE_LEFT": "VEER_LEFT", "TURN_LEFT": "VEER_LEFT",
        "RIGHT": "VEER_RIGHT", "GO_RIGHT": "VEER_RIGHT", "MOVE_RIGHT": "VEER_RIGHT", "TURN_RIGHT": "VEER_RIGHT",
        "HAZARD_AHEAD": "HAZARD", "DANGER": "HAZARD",
        "FORWARD": "CLEAR", "GO": "CLEAR", "GO_FORWARD": "CLEAR", "CONTINUE": "CLEAR", "NONE": "CLEAR",
        "HALT": "STOP",
    }
    return aliases.get(t, INVALID)

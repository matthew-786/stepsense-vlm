"""Hand-written decision rules: detector boxes -> one StepSense cue.

This is the "classic" StepSense pipeline the team planned (detector + if/then logic).
Without the depth camera we use two monocular proxies for distance:
  * how low the box's bottom edge is in the frame (closer objects touch the ground lower), and
  * how much of the frame the box covers.
All thresholds live in configs/default.yaml so they are not hidden in code.
"""

from dataclasses import dataclass

from .cues import normalize_cue


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    score: float


DEFAULT_RULES = {
    "corridor": [0.30, 0.70],   # walking corridor, as fraction of image width
    "near_bottom": 0.60,        # box bottom below this fraction of height => near
    "near_area": 0.08,          # or box covers more than this fraction of the image => near
    "block_span": [0.15, 0.85], # a near box spanning this whole range blocks both sides => STOP
    "very_near_area": 0.45,     # a box this large is right in front of the user => STOP
}


def _overlap(a1, a2, b1, b2):
    return max(0.0, min(a2, b2) - max(a1, b1))


def boxes_to_cue(boxes, width, height, hazard_labels=(), rules=None):
    """Return (cue, explanation) for a list of Box objects."""
    r = {**DEFAULT_RULES, **(rules or {})}
    c1, c2 = r["corridor"][0] * width, r["corridor"][1] * width
    hazard_labels = {h.lower() for h in hazard_labels}

    near_in_path = []
    for b in boxes:
        in_corridor = _overlap(b.x1, b.x2, c1, c2) > 0
        area = (b.x2 - b.x1) * (b.y2 - b.y1) / float(width * height)
        near = (b.y2 / height) >= r["near_bottom"] or area >= r["near_area"]
        if not (in_corridor and near):
            continue
        if b.label.lower() in hazard_labels:
            return "HAZARD", f"{b.label} on the ground in the walking path"
        near_in_path.append((b, area))

    if not near_in_path:
        return "CLEAR", "no near object in the walking corridor"

    # Blocking checks
    left_edge = min(b.x1 for b, _ in near_in_path) / width
    right_edge = max(b.x2 for b, _ in near_in_path) / width
    biggest, big_area = max(near_in_path, key=lambda t: t[1])
    if big_area >= r["very_near_area"]:
        return "STOP", f"{biggest.label} fills the view (very close)"
    if left_edge <= r["block_span"][0] and right_edge >= r["block_span"][1]:
        return "STOP", "obstacles span the whole path"

    # Steer toward the side with more free width.
    free_left = left_edge
    free_right = 1.0 - right_edge
    cue = "VEER_LEFT" if free_left >= free_right else "VEER_RIGHT"
    return normalize_cue(cue), f"{biggest.label} ahead; more free space on the {'left' if cue == 'VEER_LEFT' else 'right'}"

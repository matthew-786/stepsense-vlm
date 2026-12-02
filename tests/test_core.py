"""Unit tests for parsing, rules and metrics (no GPU, no model downloads):  pytest -q"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stepsense_vlm.cues import INVALID, normalize_cue  # noqa: E402
from stepsense_vlm.metrics import summarize  # noqa: E402
from stepsense_vlm.parse import parse_output  # noqa: E402
from stepsense_vlm.rules import Box, boxes_to_cue  # noqa: E402


def test_parse_json():
    out = parse_output('```json\n{"obstacles": [], "free_side": "left", "cue": "VEER_LEFT", "reason": "pole"}\n```')
    assert out["cue"] == "VEER_LEFT" and out["json_ok"]


def test_parse_truncated_json():
    out = parse_output('{"obstacles": [{"name": "stairs"}], "cue": "HAZARD", "reason": "steps go do')
    assert out["cue"] == "HAZARD" and out["method"] == "json_field"


def test_parse_plain_and_loose():
    assert parse_output("STOP")["cue"] == "STOP"
    assert parse_output("Veer left.")["cue"] == "VEER_LEFT"
    assert parse_output("I cannot tell")["cue"] == INVALID


def test_normalize():
    assert normalize_cue("veer-right") == "VEER_RIGHT"
    assert normalize_cue("banana") == INVALID


def test_rules():
    W, H = 1000, 1000
    assert boxes_to_cue([], W, H)[0] == "CLEAR"
    # far object in corridor (small, high in frame) -> CLEAR
    assert boxes_to_cue([Box(450, 300, 520, 400, "pole", .9)], W, H)[0] == "CLEAR"
    # near pole right of center -> go left
    assert boxes_to_cue([Box(550, 300, 650, 900, "pole", .9)], W, H)[0] == "VEER_LEFT"
    # near pole left of center -> go right
    assert boxes_to_cue([Box(350, 300, 450, 900, "pole", .9)], W, H)[0] == "VEER_RIGHT"
    # wall across the whole path -> STOP
    assert boxes_to_cue([Box(50, 200, 950, 900, "fence", .9)], W, H)[0] == "STOP"
    # hazard label wins
    assert boxes_to_cue([Box(400, 700, 600, 950, "stairs", .9)], W, H, hazard_labels=["stairs"])[0] == "HAZARD"


def test_metrics():
    t = ["CLEAR", "STOP", "HAZARD", "VEER_LEFT", "VEER_RIGHT", "CLEAR"]
    p = ["CLEAR", "CLEAR", "HAZARD", "VEER_RIGHT", "VEER_RIGHT", "STOP"]
    s = summarize(t, p, [1, 2, 3, 4, 5, 6])
    assert abs(s["accuracy"] - 3 / 6) < 1e-9
    assert s["critical_miss_rate"] == 0.5      # STOP -> CLEAR
    assert s["false_alert_rate"] == 0.5        # one of two CLEAR got STOP
    assert s["wrong_direction_rate"] == 0.5    # VEER_LEFT -> VEER_RIGHT


def test_policy():
    from stepsense_vlm.policy import apply_policy
    raw = '{"obstacles": [{"name": "staircase", "position": "center"}], "free_side": "both", "cue": "STOP"}'
    assert apply_policy(raw, "STOP") == "HAZARD"
    raw = '{"obstacles": [{"name": "pole"}], "free_side": "left", "cue": "STOP"}'
    assert apply_policy(raw, "STOP") == "STOP"
    assert apply_policy(raw, "STOP", "hazard_names+side") == "VEER_LEFT"
    assert apply_policy("not json", "CLEAR") == "CLEAR"

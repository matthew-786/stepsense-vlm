"""Improvement: "the VLM perceives, code decides".

Finding from the first benchmark: in JSON mode the VLM usually NAMES the hazard correctly
("curb", "staircase", "crack") but then writes STOP instead of HAZARD. Its left/right and
distance fields are unreliable (it copies the first option of the schema: "left", "near").

So the improved system keeps the generative scene description and replaces only the final
decision with a fixed rule taken from the StepSense cue definition
("HAZARD = stairs, curb, hole, bump, platform edge"). The word list was written from that
definition, not tuned on the eval set.

Policies
  hazard_names       : if any generated obstacle name is a ground hazard -> HAZARD, else keep the VLM's cue
  hazard_names+side  : additionally turn STOP into VEER_<free_side> when the VLM says one side is free
                       (tests whether the VLM's spatial fields can be trusted; they cannot, see README)
"""

import json
import re

HAZARD_WORDS = re.compile(r"stair|step|curb|kerb|hole|pothole|bump|crack|edge|drop|uneven|ledge")


def scene_from_raw(raw):
    try:
        return json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
    except Exception:
        return None


def apply_policy(raw, cue, policy="hazard_names"):
    """Return the cue after applying a post-generation decision policy to the VLM's JSON scene."""
    if policy in (None, "", "none"):
        return cue
    scene = scene_from_raw(raw or "")
    if not isinstance(scene, dict):
        return cue
    names = " ".join(str(o.get("name", "")).lower() for o in scene.get("obstacles", []) if isinstance(o, dict))
    if HAZARD_WORDS.search(names):
        return "HAZARD"
    if policy == "hazard_names+side" and cue == "STOP" and scene.get("free_side") in ("left", "right"):
        return "VEER_" + scene["free_side"].upper()
    return cue

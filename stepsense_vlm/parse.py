"""Turn raw VLM text into a cue. Robust to code fences, extra prose and truncated JSON."""

import json
import re

from .cues import CUES, INVALID, normalize_cue

_CUE_RE = re.compile(r"\b(" + "|".join(CUES) + r")\b", re.IGNORECASE)
_CUE_FIELD_RE = re.compile(r'"cue"\s*:\s*"([^"]+)"', re.IGNORECASE)


def _extract_json(text: str):
    """Return the first parseable {...} object in text, or None."""
    cleaned = re.sub(r"```(?:json)?", "", text)
    start = cleaned.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(cleaned)):
            if cleaned[i] == "{":
                depth += 1
            elif cleaned[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(cleaned[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = cleaned.find("{", start + 1)
    return None


def parse_output(text: str) -> dict:
    """Parse model output.

    Returns dict with:
      cue        canonical cue or INVALID
      json_ok    True if a well-formed JSON object was found
      scene      the parsed JSON (or None)
      method     which rule produced the cue: json | json_field | keyword | none
    """
    text = text or ""
    scene = _extract_json(text)
    if isinstance(scene, dict) and "cue" in scene:
        cue = normalize_cue(scene.get("cue"))
        if cue != INVALID:
            return {"cue": cue, "json_ok": True, "scene": scene, "method": "json"}

    m = _CUE_FIELD_RE.search(text)  # truncated JSON that still has a cue field
    if m and normalize_cue(m.group(1)) != INVALID:
        return {"cue": normalize_cue(m.group(1)), "json_ok": False, "scene": None, "method": "json_field"}

    # Plain answer ("VEER_LEFT", "Veer left."). Take the LAST mention: models often restate options first.
    up = text.upper().replace("-", "_").replace("VEER LEFT", "VEER_LEFT").replace("VEER RIGHT", "VEER_RIGHT")
    hits = _CUE_RE.findall(up)
    if hits:
        return {"cue": hits[-1].upper(), "json_ok": False, "scene": None, "method": "keyword"}

    single = normalize_cue(text.strip().strip(".").strip())
    if single != INVALID:
        return {"cue": single, "json_ok": False, "scene": None, "method": "keyword"}
    return {"cue": INVALID, "json_ok": False, "scene": None, "method": "none"}

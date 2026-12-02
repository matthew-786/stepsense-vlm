"""The systems we compare. Every system has the same interface:

    system = build_system(cfg_entry, device)
    out = system.predict(pil_image)   # {"cue", "raw", "latency_ms", ...}

Systems
  vlm        - generative vision-language model that writes the cue (Qwen2.5-VL by default)
  yolo_rules - closed-vocabulary YOLO detector (COCO classes) + hand rules  [team's planned pipeline]
  owl_rules  - open-vocabulary OWLv2 detector (text queries) + the same hand rules
  mock       - random/deterministic stand-in so the pipeline can be tested without a GPU
"""

import hashlib
import time

from .cues import CUES, FAILSAFE_CUE, INVALID
from .parse import parse_output
from .policy import apply_policy
from .prompts import MAX_NEW_TOKENS, PROMPTS, SYSTEM_PROMPT
from .rules import Box, boxes_to_cue


def _sync(device):
    try:
        import torch
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def get_device():
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    return device


# --------------------------------------------------------------------------- VLM
class VLMCuePlanner:
    """Generative cue planner: image + prompt -> autoregressively generated text -> cue."""

    def __init__(self, model_id, prompt="json", max_pixels=None, min_pixels=None, device="cuda",
                 dtype="bfloat16", failsafe=False, policy=None):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device, self.prompt_name, self.failsafe, self.policy = device, prompt, failsafe, policy
        proc_kwargs = {}
        if "qwen" in model_id.lower():  # Qwen2.5-VL resizes images to a pixel budget (dynamic resolution)
            if max_pixels:
                proc_kwargs["max_pixels"] = int(max_pixels)
            if min_pixels:
                proc_kwargs["min_pixels"] = int(min_pixels)
        self.processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)
        torch_dtype = getattr(torch, dtype) if device != "cpu" else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch_dtype).to(device)
        self.model.eval()
        self.max_new_tokens = MAX_NEW_TOKENS[prompt]

    def _inputs(self, image):
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPTS[self.prompt_name]}]},
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.processor(text=[text], images=[image], return_tensors="pt").to(self.device)

    def predict(self, image):
        import torch
        image = image.convert("RGB")
        _sync(self.device)
        t0 = time.perf_counter()
        inputs = self._inputs(image)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        _sync(self.device)
        latency = (time.perf_counter() - t0) * 1000
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        raw = self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
        parsed = parse_output(raw)
        cue = apply_policy(raw, parsed["cue"], self.policy) if parsed["cue"] != INVALID else INVALID
        if cue == INVALID and self.failsafe:
            cue = FAILSAFE_CUE
        return {
            "cue": cue,
            "parsed_cue": parsed["cue"],
            "json_ok": parsed["json_ok"],
            "parse_method": parsed["method"],
            "raw": raw,
            "latency_ms": latency,
            "n_image_tokens": int((inputs["input_ids"] == getattr(self.model.config, "image_token_id", -1)).sum()),
            "n_new_tokens": int(new_tokens.shape[1]),
        }


# --------------------------------------------------------------------- detectors
class YoloRules:
    """Pretrained YOLO (80 COCO classes) + hand rules. COCO has no stairs/curb/hole classes."""

    def __init__(self, weights="yolov8n.pt", conf=0.25, rules=None, device="cuda"):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf, self.rules, self.device = conf, rules, device
        self.hazard_labels = ()  # nothing in COCO is a ground hazard

    def detect(self, image):
        res = self.model.predict(image, conf=self.conf, verbose=False,
                                 device=0 if str(self.device).startswith("cuda") else "cpu")[0]
        names = res.names
        boxes = []
        for xyxy, cls, sc in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
            boxes.append(Box(*xyxy, label=names[int(cls)], score=float(sc)))
        return boxes

    def predict(self, image):
        image = image.convert("RGB")
        _sync(self.device)
        t0 = time.perf_counter()
        boxes = self.detect(image)
        cue, why = boxes_to_cue(boxes, image.width, image.height, self.hazard_labels, self.rules)
        _sync(self.device)
        return {"cue": cue, "raw": why, "latency_ms": (time.perf_counter() - t0) * 1000,
                "boxes": [(round(b.x1), round(b.y1), round(b.x2), round(b.y2), b.label, round(b.score, 2)) for b in boxes]}


class OwlRules(YoloRules):
    """Open-vocabulary OWLv2: detects whatever the text queries name, then the same hand rules."""

    def __init__(self, model_id="google/owlv2-base-patch16-ensemble", queries=(), hazard_labels=(),
                 threshold=0.2, rules=None, device="cuda"):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(device).eval()
        self.queries, self.hazard_labels = list(queries), tuple(hazard_labels)
        self.threshold, self.rules, self.device, self.torch = threshold, rules, device, torch

    def detect(self, image):
        torch = self.torch
        inputs = self.processor(text=[self.queries], images=image, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        # OWLv2 pads the image to a square, so boxes are relative to a (S x S) canvas.
        side = max(image.width, image.height)
        target = torch.tensor([[side, side]], device=self.device)
        post = getattr(self.processor, "post_process_grounded_object_detection", None) \
            or self.processor.post_process_object_detection
        try:
            res = post(outputs=outputs, threshold=self.threshold, target_sizes=target)[0]
        except TypeError:
            res = self.processor.post_process_object_detection(outputs=outputs, threshold=self.threshold,
                                                               target_sizes=target)[0]
        boxes = []
        for box, lab, sc in zip(res["boxes"].tolist(), res["labels"].tolist(), res["scores"].tolist()):
            x1, y1, x2, y2 = box
            boxes.append(Box(max(0, x1), max(0, y1), min(image.width, x2), min(image.height, y2),
                             label=self.queries[int(lab)], score=float(sc)))
        return boxes


# -------------------------------------------------------------------------- mock
class MockSystem:
    """Deterministic fake system (hash of the image bytes). Used for tests and dry runs only."""

    def __init__(self, seed=0, **_):
        self.seed = seed

    def predict(self, image):
        h = hashlib.md5(image.tobytes()[:4096] + str(self.seed).encode()).hexdigest()
        cue = CUES[int(h, 16) % len(CUES)]
        raw = '{"obstacles": [], "free_side": "both", "cue": "%s", "reason": "mock"}' % cue
        return {"cue": cue, "parsed_cue": cue, "json_ok": True, "parse_method": "json", "raw": raw,
                "latency_ms": 1.0 + int(h[:2], 16) / 10}


def build_system(entry, device, rules=None):
    kind = entry["type"]
    p = entry.get("params", {})
    if kind == "vlm":
        return VLMCuePlanner(device=device, **p)
    if kind == "yolo_rules":
        return YoloRules(rules=rules, device=device, **p)
    if kind == "owl_rules":
        return OwlRules(rules=rules, device=device, **p)
    if kind == "mock":
        return MockSystem(**p)
    raise ValueError(f"unknown system type {kind}")

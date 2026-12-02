"""Live demo: webcam or uploaded photo -> VLM cue (+ reasoning) vs. YOLO+rules baseline, with ankle-band display.

  python scripts/demo_app.py            # opens http://127.0.0.1:7861
  python scripts/demo_app.py --mock     # UI only, no models (for testing)
"""

import argparse
import json
import sys
from pathlib import Path

import gradio as gr
import yaml
from PIL import ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stepsense_vlm.cues import HAPTIC_PATTERNS  # noqa: E402
from stepsense_vlm.systems import MockSystem, VLMCuePlanner, YoloRules  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--mock", action="store_true")
ap.add_argument("--port", type=int, default=7861)
ap.add_argument("--share", action="store_true", help="public gradio link (e.g. to demo from a phone)")
args = ap.parse_args()
cfg = yaml.safe_load(open(args.config, encoding="utf-8"))

if args.mock:
    vlm, base = MockSystem(seed=1), MockSystem(seed=2)
else:
    from stepsense_vlm.systems import get_device
    device = get_device()
    print("loading VLM ...")
    vlm = VLMCuePlanner(device=device, **cfg["demo"]["vlm"])
    print("loading YOLO baseline ...")
    base = YoloRules(device=device, rules=cfg.get("rules"), **cfg["demo"]["baseline"])

BAND_CSS = """
.bands{display:flex;gap:28px;justify-content:center;align-items:flex-end;padding:10px 0}
.band{width:92px;height:92px;border-radius:50%;display:flex;align-items:center;justify-content:center;
      font:600 14px system-ui;border:3px solid #bbb;color:#555;background:#f3f3f3}
.band.on{background:#257de0;border-color:#1a5fae;color:#fff;animation:p .6s ease-in-out infinite alternate}
.band.long{background:#ec4647;border-color:#b22d2e;color:#fff}
.band.double{background:#f47230;border-color:#b8521d;color:#fff;animation:p .25s ease-in-out 4 alternate}
@keyframes p{from{transform:scale(1)}to{transform:scale(1.12)}}
.cue{font:700 30px system-ui;text-align:center;margin:4px 0}
.sub{font:14px system-ui;text-align:center;color:#666}
"""


def bands_html(cue, latency):
    pat = HAPTIC_PATTERNS.get(cue, {"left": "double", "right": "double", "text": "Fail-safe"})
    cls = {"off": "", "pulse": "on", "long": "long", "double": "double"}
    return (f"<div class='cue'>{cue.replace('_', ' ')}</div><div class='sub'>{pat['text']} · {latency:,.0f} ms</div>"
            f"<div class='bands'><div class='band {cls[pat['left']]}'>LEFT</div>"
            f"<div class='band {cls[pat['right']]}'>RIGHT</div></div>")


def run(image):
    if image is None:
        return None, "", "", "", ""
    image = image.convert("RGB")
    v = vlm.predict(image)
    b = base.predict(image)
    annotated = image.copy()
    d = ImageDraw.Draw(annotated)
    w = annotated.width
    d.rectangle([0.30 * w, 0, 0.70 * w, annotated.height], outline=(37, 125, 224), width=2)  # walking corridor
    for x1, y1, x2, y2, lab, sc in b.get("boxes", []):
        d.rectangle([x1, y1, x2, y2], outline=(244, 114, 48), width=3)
        d.text((x1 + 4, y1 + 4), f"{lab} {sc:.2f}", fill=(244, 114, 48))
    raw = v["raw"]
    try:
        raw = json.dumps(json.loads(raw[raw.find("{"): raw.rfind("}") + 1]), indent=2)
    except Exception:
        pass
    return annotated, bands_html(v["cue"], v["latency_ms"]), raw, bands_html(b["cue"], b["latency_ms"]), b["raw"]


with gr.Blocks(title="StepSense-VLM demo", css=BAND_CSS) as app:
    gr.Markdown("## StepSense-VLM · chest camera → one haptic cue")
    with gr.Row():
        with gr.Column(scale=5):
            inp = gr.Image(sources=["webcam", "upload"], type="pil", label="Chest camera frame")
            go = gr.Button("Get cue", variant="primary")
            ann = gr.Image(label="Baseline detections (orange) · walking corridor (blue)")
        with gr.Column(scale=4):
            gr.Markdown("### Generative VLM (Qwen2.5-VL-3B)")
            v_html = gr.HTML()
            v_raw = gr.Code(label="Model output (scene JSON)", language="json")
            gr.Markdown("### Baseline: YOLOv8n + rules")
            b_html = gr.HTML()
            b_raw = gr.Textbox(label="Rule explanation")
    go.click(run, [inp], [ann, v_html, v_raw, b_html, b_raw])
    ex_dir = Path(cfg["paths"]["eval_dir"]) / "images"
    examples = sorted(ex_dir.glob("*.jpg"))[:12] if ex_dir.exists() else []
    if examples:
        gr.Examples([[str(p)] for p in examples], inputs=[inp])

if __name__ == "__main__":
    app.launch(server_port=args.port, inbrowser=True, share=args.share)

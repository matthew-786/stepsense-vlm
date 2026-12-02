"""Click-through labeling tool for the eval set (ground truth = a human's chosen cue).

  python scripts/label_tool.py            -> opens http://127.0.0.1:7860

Labels are saved to data/eval/labels.csv after every click, so you can stop and resume.
Label as if YOU were guiding a blind pedestrian walking straight ahead from the camera position.
"""

import argparse
import csv
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stepsense_vlm.cues import CUE_DEFINITIONS, CUES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--eval_dir", type=Path, default=Path("data/eval"))
ap.add_argument("--port", type=int, default=7860)
args = ap.parse_args()

manifest = list(csv.DictReader(open(args.eval_dir / "manifest.csv", encoding="utf-8")))
labels_path = args.eval_dir / "labels.csv"
labels = {}
if labels_path.exists():
    labels = {r["id"]: r for r in csv.DictReader(open(labels_path, encoding="utf-8"))}


def save():
    with open(labels_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "cue", "head_height", "notes"])
        w.writeheader()
        for row in manifest:
            if row["id"] in labels:
                w.writerow(labels[row["id"]])


def first_unlabeled():
    for i, r in enumerate(manifest):
        if r["id"] not in labels:
            return i
    return len(manifest) - 1


def show(i):
    i = max(0, min(int(i), len(manifest) - 1))
    r = manifest[i]
    cur = labels.get(r["id"], {})
    done = len(labels)
    info = (f"**{i + 1} / {len(manifest)}**  ·  labeled {done}  ·  id `{r['id']}`  ·  source: {r['source']} "
            f"{('(' + r['source_class'] + ')') if r['source_class'] else ''}  ·  current label: **{cur.get('cue', '—')}**")
    return str(args.eval_dir / r["file"]), info, i, cur.get("head_height", "False") == "True", cur.get("notes", "")


def make_label(cue):
    def fn(i, head, notes):
        r = manifest[int(i)]
        labels[r["id"]] = {"id": r["id"], "cue": cue, "head_height": str(bool(head)), "notes": notes or ""}
        save()
        nxt = int(i) + 1 if int(i) + 1 < len(manifest) else int(i)
        img, info, idx, _, _ = show(nxt)
        return img, info, idx, False, ""
    return fn


guide = "\n".join(f"- **{c}** — {CUE_DEFINITIONS[c]}" for c in CUES) + \
    "\n- **EXCLUDE** — unusable image (blurry, not a walking view, duplicate)." + \
    "\n\nPriority if several apply: HAZARD > STOP > VEER > CLEAR. Tick *head-height* if the main obstacle is above the waist."

with gr.Blocks(title="StepSense labeler") as app:
    gr.Markdown("## StepSense ground-truth labeler")
    with gr.Row():
        with gr.Column(scale=3):
            img = gr.Image(type="filepath", height=560, label=None)
            info = gr.Markdown()
        with gr.Column(scale=2):
            gr.Markdown(guide)
            head = gr.Checkbox(label="head-height obstacle")
            notes = gr.Textbox(label="notes (optional)")
            btns = {c: gr.Button(c, variant="primary" if c in ("STOP", "HAZARD") else "secondary") for c in CUES}
            excl = gr.Button("EXCLUDE", variant="stop")
            with gr.Row():
                prev_b, next_b = gr.Button("◀ prev"), gr.Button("next ▶")
    idx = gr.State(first_unlabeled())
    outs = [img, info, idx, head, notes]
    for c, b in btns.items():
        b.click(make_label(c), [idx, head, notes], outs)
    excl.click(make_label("EXCLUDE"), [idx, head, notes], outs)
    prev_b.click(lambda i: show(int(i) - 1), [idx], outs)
    next_b.click(lambda i: show(int(i) + 1), [idx], outs)
    app.load(lambda i: show(i), [idx], outs)

if __name__ == "__main__":
    app.launch(server_port=args.port, inbrowser=True)

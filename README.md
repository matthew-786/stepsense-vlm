# StepSense-VLM — a generative vision-language cue planner for a wearable navigation aid

**ECE 649 Generative AI · Fall 2026 · Final project · Team of 1: Matthew Lopez (mjl364@miami.edu)**

StepSense (my ECE 481 senior-design project with Arwen Gaviola and Georgia Furman) is a wearable for blind and
visually impaired pedestrians. A chest camera looks ahead, a Raspberry Pi 4 picks **one** navigation cue, and two
ankle bands vibrate: left band = veer left, right band = veer right, both twice = stop, both long = hazard
(stairs, curb, hole). The team's planned pipeline is a **YOLO detector + hand-written if/then rules**.

**Question this project answers:** can a *generative* vision-language model (VLM) replace the hand rules and
produce the cue directly from the image, and how does it compare in accuracy, safety and speed?

| Cue | Meaning | Ankle bands |
|---|---|---|
| `CLEAR` | path free for ~3 m | off |
| `VEER_LEFT` / `VEER_RIGHT` | obstacle ahead, open space on that side | that side pulses |
| `STOP` | path blocked or obstacle < ~1 m | both pulse twice |
| `HAZARD` | stairs, curb, hole, bump, platform edge in the path | both buzz long |

## Architecture

```
                         ┌───────────────── generative (this project) ──────────────────┐
 chest camera frame ──►  │ Qwen2.5-VL-3B: vision encoder → image tokens → LLM decoder     │ ──► parse ──► cue ──► ankle bands
                         │ prompt = cue definitions + priority rule (+ JSON scene schema) │     (fail-safe: unparseable → STOP)
                         └────────────────────────────────────────────────────────────────┘
 baselines (same frame):   YOLOv8n (80 COCO classes)  ─┐
                           OWLv2 (open-vocab queries) ─┴► monocular rules (corridor, box size/bottom) ──► cue
```

* **Generative component:** `Qwen/Qwen2.5-VL-3B-Instruct`, a multimodal transformer that generates text
  autoregressively, conditioned on the image tokens. It *writes* the cue (and, with the JSON prompt, a structured
  scene description: obstacle, position, distance, **height**) instead of classifying boxes.
* **Baseline 1 — YOLOv8n + rules:** the team's planned pipeline before custom fine-tuning. Closed vocabulary:
  COCO has no class for stairs, curbs, holes, poles or fences.
* **Baseline 2 — OWLv2 + rules:** an open-vocabulary detector given text queries (pole, fence, hole, stairs, …)
  feeding the **same** rules. This separates "the VLM wins because it knows more words" from "the VLM wins because
  it reasons about the scene".

### Experiments (all on the same human-labeled eval set)

| System | What changes | Why |
|---|---|---|
| `yolo_rules` | baseline | team's planned pipeline |
| `owlv2_rules` | open-vocabulary detector | fairer baseline |
| `vlm_direct_hi` | VLM answers one word | fastest generative variant |
| `vlm_json_hi` | VLM writes a JSON scene description, then the cue | **ablation 1:** does structured reasoning help? |
| `vlm_json_lo` | same, 1/4 of the pixel budget (≈200k px) | **ablation 2:** accuracy vs. latency toward Pi deployment |
| `vlm_json_hi_policy` | JSON scene from the VLM, final cue by a fixed hazard rule | **improvement**, designed from the failure analysis |
| `vlm_json_hi_policy_side` | + steer by the VLM's `free_side` field | tests whether the VLM's spatial fields can be trusted |

**Metrics** (`stepsense_vlm/metrics.py`): accuracy with 95% bootstrap CI, macro-F1, per-cue recall, and three
safety metrics: **missed STOP/HAZARD** (said CLEAR when it should have warned), **false-alert rate** (vibrated on a
clear path), **wrong-direction rate** (sent the user toward the obstacle), plus invalid-output rate, median/p95
latency and peak GPU memory.

## Repository layout

```
configs/default.yaml        all systems, prompts variants, rule thresholds, OWLv2 queries
stepsense_vlm/              library: cues, prompts, parser, rules, policy, systems (VLM / detectors / mock), metrics
scripts/build_eval_set.py   sample public dataset + own photos -> data/eval/
scripts/label_tool.py       click-through ground-truth labeler (Gradio)
scripts/run_eval.py         run every system -> results/predictions/*.csv
scripts/analyze.py          metrics, figures, failure gallery -> results/
scripts/demo_app.py         live webcam/upload demo with ankle-band display
tests/                      unit tests (no GPU needed)
data/eval/                  the evaluation images, manifest.csv, labels.csv
results/                    predictions, metrics.csv, summary.md, figures/
```

## Setup

Tested on: Windows 11, Python 3.11, NVIDIA RTX 5070 Ti Laptop GPU (12 GB). Any CUDA GPU with ≥ 10 GB works;
CPU works but the VLM is very slow.

```bash
python -m venv .venv
.venv\Scripts\activate                     # macOS/Linux: source .venv/bin/activate
# PyTorch with CUDA. RTX 50-series (Blackwell) needs the CUDA 12.8 build:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pytest -q                                   # 7 tests, no GPU needed
```

Models download automatically from Hugging Face on first use (~7.5 GB for Qwen2.5-VL-3B, ~0.6 GB OWLv2,
6 MB YOLOv8n). No API keys are needed. Optional pre-download: `hf download Qwen/Qwen2.5-VL-3B-Instruct`.

## Reproduce the results

The labeled eval set and all predictions are committed, so **the numbers can be regenerated without a GPU**:

```bash
python scripts/analyze.py                   # results/metrics.csv, summary.md, figures/
```

Re-running the models (≈ 20–30 min on an RTX 5070 Ti):

```bash
python scripts/run_eval.py --overwrite      # all systems in configs/default.yaml
python scripts/run_eval.py --only vlm_json_hi --limit 10   # quick check of one system
python scripts/analyze.py
```

Pipeline check without any model or GPU: `python scripts/run_eval.py --mock`.

### Building the eval set from scratch

1. Download the [Obstacles Avoidance Assistance for Visually Impaired](https://data.mendeley.com/datasets/xwhnp82rhk/1)
   dataset (CC BY 4.0) and unzip it to `data/raw/obstacles/`.
2. Put your own chest-height photos (stairs, overhead obstacles, clear paths, …) in `data/raw/own/`.
3. `python scripts/build_eval_set.py --dataset_dir data/raw/obstacles --own_dir data/raw/own --per_class 20`
4. `python scripts/label_tool.py` and click one cue per image (definitions are shown in the tool).

## Live demo

```bash
python scripts/demo_app.py                  # http://127.0.0.1:7861 — webcam or upload
python scripts/demo_app.py --mock           # UI only, no models
```

Shows the VLM's cue, its JSON reasoning and animated ankle bands next to the YOLO+rules baseline with its boxes.

## Results

100 human-labeled images (80 from the Mendeley obstacle set, 20 of my own on the UM campus;
CLEAR 11, VEER_LEFT 10, VEER_RIGHT 12, STOP 22, HAZARD 45). RTX 5070 Ti Laptop GPU. Full table:
[`results/summary.md`](results/summary.md); figures in `results/figures/`.

| System | Accuracy (95% CI) | Missed STOP/HAZARD ↓ | False alerts ↓ | Wrong direction ↓ | HAZARD recall | Median latency |
|---|---|---|---|---|---|---|
| YOLOv8n + rules | 16% (9–23) | 85% | 27% | 9% | 0% | 12 ms |
| OWLv2 + rules | 39% (29–49) | 19% | 64% | 18% | 60% | 332 ms |
| **VLM direct** | **62% (53–71)** | **1%** | 27% | 0%* | 73% | 514 ms |
| VLM JSON | 45% (36–55) | 0% | 100% | 9% | 60% | 3,386 ms |
| VLM JSON low-res | 43% (33–53) | 0% | 100% | 9% | 60% | 3,062 ms |
| **VLM JSON + hazard policy** | 57% (48–67) | 0% | 100% | 9% | **89%** | 3,386 ms |
| VLM JSON + hazard + side policy | 52% (42–61) | 0% | 100% | 23% | 89% | 3,386 ms |

\* VLM direct never outputs VEER, so it can't steer the wrong way. Its VEER recall is 0%.

**Findings**

1. **Generative beats rules.** VLM direct vs. OWLv2 + rules: 62% vs 39%, paired McNemar p < 0.001. The team's
   planned YOLO pipeline stays silent on 85% of STOP/HAZARD images (COCO has no curb/hole/pole/fence class); the VLM on 1%.
2. **Structured "think first" prompting hurt.** JSON vs direct: 45% vs 62% (22 images worse, 5 better, p = 0.002).
   After listing an obstacle the model never answers CLEAR, so every clear path triggers an alert.
3. **Resolution is not the bottleneck.** 529 → 256 image tokens: 45% → 43% (p = 0.77), only 10% faster.
   Latency is dominated by decoding: ~2 generated tokens (direct) vs ~81 (JSON).
4. **It knows *what*, not *where*.** VEER_LEFT recall is 0% for every VLM variant. In the JSON fields the model
   writes "near" 97% and "left" 65% of the time, the first option listed in the schema, regardless of the image
   (`figures/schema_anchoring.png`). It often names the hazard ("stairs", "curb") and then picks STOP.
5. **Improvement: the VLM perceives, code decides.** Applying a fixed hazard-word rule (from the cue definition,
   not tuned on the test set) to the VLM's own JSON raises accuracy 45% → 57% and HAZARD recall 60% → 89%:
   15 answers changed, 13 fixed, 1 broken (McNemar p = 0.002). Also steering by the VLM's `free_side` field makes it
   worse (wrong direction 9% → 23%). JSON + policy and VLM direct are statistically tied (57% vs 62%, p = 0.42).

**Caveat on the improvement:** it was designed after looking at the benchmark's failures (as the project asks)
and evaluated on the same 100 images; there is no separate held-out set. The rule has no tuned parameters.

## What was inherited vs. what I built

| Inherited (cited below) | Built for this project |
|---|---|
| Qwen2.5-VL-3B-Instruct weights, OWLv2 weights, YOLOv8n weights | cue vocabulary + haptic mapping from the StepSense spec |
| Hugging Face `transformers`, Ultralytics, Gradio, PyTorch | prompt design (direct vs. structured JSON) and robust output parser with fail-safe |
| Mendeley obstacle images | monocular rule baseline shared by both detectors |
| StepSense concept (team) | eval set construction + human ground-truth labels, own photos |
| | safety-oriented metrics, ablations, failure analysis, hazard-policy improvement, demo app |

## Limitations

* **Latency:** a 3B VLM takes hundreds of ms per frame on a laptop GPU, far from the 50 ms StepSense budget and
  infeasible on a Raspberry Pi 4. Realistic deployment is a hybrid: fast detector for every frame, VLM as a
  slower "scene understanding" layer (or on a phone/Jetson), or distillation of VLM labels into a small model.
* **Single frames, no depth:** the eval uses still photos; StepSense has a stereo depth camera and video.
  Distance is inferred from appearance only (both for the VLM and the rules).
* **Small eval set, one labeler:** ~100 images labeled by one person; confidence intervals are reported.
* **Privacy:** photos are processed locally; no image leaves the machine.

## Citations

* Qwen Team. *Qwen2.5-VL Technical Report*, arXiv:2502.13923 (2025). Model: `Qwen/Qwen2.5-VL-3B-Instruct`.
* Minderer, Gritsenko, Houlsby. *Scaling Open-Vocabulary Object Detection* (OWLv2), NeurIPS 2023. Model: `google/owlv2-base-patch16-ensemble`.
* Jocher et al. *Ultralytics YOLOv8* (AGPL-3.0), https://github.com/ultralytics/ultralytics.
* Obstacles Avoidance Assistance for Visually Impaired, Mendeley Data (CC BY 4.0), https://data.mendeley.com/datasets/xwhnp82rhk/1.
* Wolf et al. *Transformers: State-of-the-Art Natural Language Processing*, EMNLP 2020 (Demos).
* Gaviola, Furman, Lopez. *StepSense* — ECE 481 Senior Design proposal, University of Miami, 2026.
* Code was written with help from Claude (Anthropic); all design decisions and results were reviewed by the author.

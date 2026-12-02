# Results

Eval set: 100 human-labeled images (CLEAR: 11, VEER_LEFT: 10, VEER_RIGHT: 12, STOP: 22, HAZARD: 45); sources: {'dataset': 80, 'own': 20}.

| System | Accuracy (95% CI) | Macro-F1 | Missed STOP/HAZARD ↓ | False alerts ↓ | Wrong direction ↓ | HAZARD recall | Own photos acc. | Median ms | VRAM GB |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv8n + rules | 16% (9%–23%) | 0.17 | 85% | 27% | 9% | 0% | 45% | 12 | — |
| OWLv2 + rules | 39% (29%–49%) | 0.26 | 19% | 64% | 18% | 60% | 40% | 332 | — |
| VLM direct | 62% (53%–71%) | 0.42 | 1% | 27% | 0% | 73% | 40% | 514 | — |
| VLM JSON | 45% (36%–55%) | 0.26 | 0% | 100% | 9% | 60% | 15% | 3,386 | 8.05 |
| VLM JSON low-res | 43% (33%–53%) | 0.26 | 0% | 100% | 9% | 60% | 15% | 3,062 | 7.77 |
| VLM JSON + hazard policy | 57% (48%–67%) | 0.31 | 0% | 100% | 9% | 89% | 40% | 3,386 | 8.05 |
| VLM JSON low-res + hazard policy | 56% (46%–66%) | 0.31 | 0% | 100% | 5% | 89% | 40% | 3,062 | 7.77 |
| VLM JSON + hazard + side policy | 52% (42%–61%) | 0.28 | 0% | 100% | 23% | 89% | 45% | 3,386 | 8.05 |

Policies are applied to the saved VLM JSON outputs (no extra model call; ~0 ms). See `stepsense_vlm/policy.py`.

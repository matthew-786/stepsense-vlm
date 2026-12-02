"""Compute metrics, figures and failure-case galleries from saved predictions (no GPU needed).

  python scripts/analyze.py

Reads  data/eval/labels.csv + data/eval/manifest.csv + results/predictions/*.csv
Also builds the "derived" systems from configs/default.yaml (post-generation decision policies
applied to saved VLM outputs; see stepsense_vlm/policy.py).
Writes results/metrics.csv, results/summary.md, results/failures_<system>.csv, results/figures/*.png
"""

import argparse
import json
import sys
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stepsense_vlm.cues import CUES, INVALID, SAFETY_CRITICAL  # noqa: E402
from stepsense_vlm.metrics import LABELS_WITH_INVALID, confusion, summarize  # noqa: E402
from stepsense_vlm.policy import apply_policy, scene_from_raw  # noqa: E402

# One job for color: baselines gray, generative blue, improved (generative + policy) dark blue.
C_BASE, C_GEN, C_IMP, C_TEXT, C_GRID = "#8a8a8a", "#7fb2f0", "#1c5cab", "#191919", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": C_TEXT,
                     "xtick.color": C_TEXT, "ytick.color": C_TEXT, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})

PRETTY = {
    "yolo_rules": "YOLOv8n + rules",
    "owlv2_rules": "OWLv2 + rules",
    "vlm_direct_hi": "VLM direct",
    "vlm_json_hi": "VLM JSON",
    "vlm_json_lo": "VLM JSON low-res",
    "vlm_json_hi_policy": "VLM JSON + hazard policy",
    "vlm_json_lo_policy": "VLM JSON low-res + hazard policy",
    "vlm_json_hi_policy_side": "VLM JSON + hazard + side policy",
    "smolvlm2_json": "SmolVLM2 JSON",
}


def pretty(n):
    return PRETTY.get(n, n)


def color(n):
    if "policy" in n:
        return C_IMP
    return C_GEN if (n.startswith("vlm") or "smolvlm" in n or n.startswith("mock")) else C_BASE


def is_gen(n):
    return color(n) != C_BASE


def bar(ax, names, vals, title, lower_better=False):
    y = np.arange(len(names))
    ax.barh(y, vals, color=[color(n) for n in names], height=0.62)
    ax.set_yticks(y, [pretty(n) for n in names])
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=C_GRID)
    ax.set_axisbelow(True)
    ax.set_title(title + ("  (lower is better)" if lower_better else ""), loc="left", fontsize=12)
    for yi, v in zip(y, vals):
        if np.isfinite(v):
            ax.text(v, yi, f" {v * 100:.0f}%", va="center", fontsize=10, color=C_TEXT)
    ax.set_xlim(0, 1.15)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))


def gallery(m, eval_dir, title, path, n_show=8):
    """Grid of misclassified images with label, prediction and the model's own reason."""
    show = m.head(n_show)
    if not len(show) or "file" not in show or show.file.isna().all():
        return
    ncol = 4
    nrow = int(np.ceil(len(show) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 5.3 * nrow), gridspec_kw={"hspace": 0.55})
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (_, r) in zip(axes, show.iterrows()):
        img_path = eval_dir / str(r.file)
        if img_path.exists():
            im = Image.open(img_path)
            im.thumbnail((640, 640))
            ax.imshow(im)
        crit = r.severity == 2
        ax.set_title(f"label {r.cue_true}\npredicted {r.cue_pred}" + ("  ⚠" if crit else ""),
                     fontsize=11, color="#c62828" if crit else C_TEXT)
        scene = scene_from_raw(str(r.raw))
        reason = scene.get("reason", "") if isinstance(scene, dict) else ""
        if isinstance(scene, dict) and scene.get("obstacles"):
            o = scene["obstacles"][0]
            reason = f"sees: {o.get('name')} ({o.get('position')}, {o.get('distance')}). " + reason
        ax.text(0.5, -0.03, "\n".join(textwrap.wrap(reason, 50)[:3]), transform=ax.transAxes,
                ha="center", va="top", fontsize=9, color="#444444")
    fig.suptitle(title + "   (⚠ = safety-critical)", x=0.01, ha="left", fontsize=14)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def severity(r):
    if r.cue_true in SAFETY_CRITICAL and r.cue_pred == "CLEAR":
        return 2
    if {r.cue_true, r.cue_pred} == {"VEER_LEFT", "VEER_RIGHT"}:
        return 2
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    eval_dir, res_dir = Path(cfg["paths"]["eval_dir"]), Path(cfg["paths"]["results_dir"])
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(eval_dir / "labels.csv", dtype=str).fillna("")
    labels = labels[labels.cue != "EXCLUDE"]
    if (eval_dir / "manifest.csv").exists():
        manifest = pd.read_csv(eval_dir / "manifest.csv", dtype=str).fillna("")
        gt = labels.merge(manifest[["id", "file", "source", "source_class"]], on="id", how="left")
    else:
        print("warning: manifest.csv missing -> no per-source metrics or image galleries")
        gt = labels.assign(file=np.nan, source="", source_class="")

    # ---- load predictions (+ derived post-generation policies)
    preds = {p.stem: pd.read_csv(p, dtype={"id": str, "cue": str, "raw": str}).fillna({"raw": "", "cue": INVALID})
             for p in (res_dir / "predictions").glob("*.csv")}
    for d in cfg.get("derived", []):
        if d["from"] in preds:
            p = preds[d["from"]].copy()
            p["cue"] = [apply_policy(raw, cue, d["policy"]) for raw, cue in zip(p.raw, p.cue)]
            preds[d["name"]] = p
    order = [s["name"] for s in cfg["systems"]] + [d["name"] for d in cfg.get("derived", [])] + \
        [s["name"] for s in cfg.get("mock_systems", [])]
    names = [n for n in order if n in preds] + sorted(set(preds) - set(order))
    if not names:
        sys.exit("no predictions found in results/predictions/")
    meta_p = res_dir / "run_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}

    rows, merged = [], {}
    for n in names:
        m = gt.merge(preds[n], on="id", how="inner", suffixes=("_true", "_pred"))
        m["severity"] = m.apply(severity, axis=1)
        merged[n] = m
        s = summarize(m.cue_true, m.cue_pred, m.latency_ms)
        s["system"] = n
        if "json_ok" in m and "json" in n:
            s["json_valid_rate"] = m.json_ok.astype(str).str.lower().eq("true").mean()
        for sub in ("dataset", "own"):
            mm = m[m.source == sub]
            s[f"acc_{sub}"] = (mm.cue_true == mm.cue_pred).mean() if len(mm) else float("nan")
            s[f"n_{sub}"] = len(mm)
        src = next((d["from"] for d in cfg.get("derived", []) if d["name"] == n), n)
        s["peak_vram_gb"] = meta.get(src, {}).get("peak_vram_gb", float("nan"))
        rows.append(s)
    df = pd.DataFrame(rows).set_index("system")
    df.to_csv(res_dir / "metrics.csv", float_format="%.4f")
    support = gt.cue.value_counts()

    # ---- headline
    fig, axes = plt.subplots(1, 3, figsize=(16, 0.55 * len(names) + 1.6))
    bar(axes[0], names, df.accuracy.values, "Cue accuracy")
    bar(axes[1], names, df.critical_miss_rate.values, "Missed STOP/HAZARD", lower_better=True)
    bar(axes[2], names, df.false_alert_rate.values, "False alerts on CLEAR", lower_better=True)
    for a in axes[1:]:
        a.set_yticklabels([])
    fig.tight_layout()
    fig.savefig(fig_dir / "headline_metrics.png", bbox_inches="tight")
    plt.close(fig)

    # ---- latency vs accuracy (measured systems only; policies add ~0 ms)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for n in [n for n in names if "policy" not in n]:
        lat, acc = df.loc[n, "latency_median_ms"], df.loc[n, "accuracy"]
        ax.scatter(lat, acc, s=110, color=color(n), edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(pretty(n), (lat, acc), textcoords="offset points", xytext=(9, 4), fontsize=10)
    ax.axvline(50, color="#ec4647", linestyle="--", linewidth=1.2)
    ax.text(52, 0.03, "50 ms StepSense budget", color="#ec4647", fontsize=9)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(5, 10000)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Median latency per frame on RTX 5070 Ti laptop (ms, log scale)")
    ax.set_ylabel("Cue accuracy")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(True, color=C_GRID)
    ax.set_axisbelow(True)
    ax.set_title("Accuracy vs. speed", loc="left")
    fig.tight_layout()
    fig.savefig(fig_dir / "latency_vs_accuracy.png", bbox_inches="tight")
    plt.close(fig)

    # ---- per-cue recall heatmap
    rec = df[[f"recall_{c}" for c in CUES]].values
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(names) + 1.5))
    ax.imshow(rec, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(CUES)), [f"{c.replace('_', ' ')}\n(n={support.get(c, 0)})" for c in CUES])
    ax.set_yticks(range(len(names)), [pretty(n) for n in names])
    for i in range(rec.shape[0]):
        for j in range(rec.shape[1]):
            v = rec[i, j]
            ax.text(j, i, "—" if not np.isfinite(v) else f"{v * 100:.0f}", ha="center", va="center",
                    color="white" if np.isfinite(v) and v > 0.6 else C_TEXT, fontsize=10)
    ax.set_title("Recall per cue (%)", loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "per_cue_recall.png", bbox_inches="tight")
    plt.close(fig)

    # ---- confusion matrices
    for n in names:
        m = merged[n]
        cm = confusion(m.cue_true, m.cue_pred)
        cols = LABELS_WITH_INVALID if cm[:, -1].sum() else CUES
        cm = cm[:, : len(cols)]
        fig, ax = plt.subplots(figsize=(6.2, 5))
        ax.imshow(cm, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(cols)), [c.replace("_", "\n") for c in cols], fontsize=9)
        ax.set_yticks(range(len(CUES)), [c.replace("_", " ") for c in CUES], fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Human label")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() * 0.55 else C_TEXT)
        ax.set_title(f"{pretty(n)}  ·  acc {df.loc[n, 'accuracy'] * 100:.0f}%", loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        fig.tight_layout()
        fig.savefig(fig_dir / f"confusion_{n}.png", bbox_inches="tight")
        plt.close(fig)

    # ---- improvement: before / after the decision policy
    imp = [n for n in ["vlm_json_hi", "vlm_json_hi_policy", "vlm_json_hi_policy_side", "vlm_direct_hi"] if n in df.index]
    if len(imp) >= 2:
        metrics = [("accuracy", "Accuracy"), ("recall_HAZARD", "HAZARD recall"), ("macro_f1", "Macro-F1"),
                   ("wrong_direction_rate", "Wrong direction ↓")]
        fig, axes = plt.subplots(1, len(metrics), figsize=(16, 0.6 * len(imp) + 1.5))
        for ax, (k, t) in zip(axes, metrics):
            bar(ax, imp, df.loc[imp, k].values, t)
        for a in axes[1:]:
            a.set_yticklabels([])
        fig.tight_layout()
        fig.savefig(fig_dir / "improvement.png", bbox_inches="tight")
        plt.close(fig)

    # ---- schema anchoring: what the JSON fields say vs. what is true
    if "vlm_json_hi" in merged:
        m = merged["vlm_json_hi"]
        fields = {"distance": Counter(), "position": Counter(), "free_side": Counter()}
        for raw in m.raw:
            sc = scene_from_raw(str(raw)) or {}
            obs = [o for o in sc.get("obstacles", []) if isinstance(o, dict)]
            if obs:
                fields["distance"][obs[0].get("distance")] += 1
                fields["position"][obs[0].get("position")] += 1
            fields["free_side"][sc.get("free_side")] += 1
        options = {"distance": ["near", "mid", "far"], "position": ["left", "center", "right"],
                   "free_side": ["left", "right", "both", "none"]}
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.0))
        for ax, (f, opts) in zip(axes, options.items()):
            tot = sum(fields[f].values()) or 1
            vals = [fields[f].get(o, 0) / tot for o in opts]
            y = np.arange(len(opts))
            ax.barh(y, vals, color=[C_IMP if i == 0 and f != "free_side" else C_GEN for i in range(len(opts))], height=0.6)
            ax.set_yticks(y, [f"{o}" + ("  (1st listed)" if i == 0 and f != "free_side" else "") for i, o in enumerate(opts)])
            ax.invert_yaxis()
            ax.set_xlim(0, 1.15)
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            ax.xaxis.grid(True, color=C_GRID)
            ax.set_axisbelow(True)
            for yi, v in zip(y, vals):
                ax.text(v, yi, f" {v * 100:.0f}%", va="center", fontsize=10)
            ax.set_title(f'"{f}" field', loc="left")
        fig.suptitle("What Qwen2.5-VL-3B wrote in the JSON fields (100 images)", x=0.01, ha="left", fontsize=13)
        fig.tight_layout()
        fig.savefig(fig_dir / "schema_anchoring.png", bbox_inches="tight")
        plt.close(fig)

    # ---- failure galleries (most severe first)
    keep = ["id", "file", "source", "source_class", "cue_true", "cue_pred", "severity", "latency_ms", "raw"]
    for n in [n for n in ["vlm_direct_hi", "vlm_json_hi_policy"] if n in merged]:
        fails = merged[n][merged[n].cue_true != merged[n].cue_pred].sort_values("severity", ascending=False, kind="stable")
        fails[[k for k in keep if k in fails]].to_csv(res_dir / f"failures_{n}.csv", index=False)
        gallery(fails, eval_dir, f"Failure cases — {pretty(n)}", fig_dir / f"failure_gallery_{n}.png")

    # ---- markdown summary
    fmt = lambda v, pct=True: "—" if pd.isna(v) else (f"{v * 100:.0f}%" if pct else f"{v:,.0f}")
    lines = ["| System | Accuracy (95% CI) | Macro-F1 | Missed STOP/HAZARD ↓ | False alerts ↓ | Wrong direction ↓ | "
             "HAZARD recall | Own photos acc. | Median ms | VRAM GB |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in df.iterrows():
        lines.append(f"| {pretty(n)} | {fmt(r.accuracy)} ({fmt(r.acc_ci_low)}–{fmt(r.acc_ci_high)}) | "
                     f"{r.macro_f1:.2f} | {fmt(r.critical_miss_rate)} | {fmt(r.false_alert_rate)} | "
                     f"{fmt(r.wrong_direction_rate)} | {fmt(r.recall_HAZARD)} | {fmt(r.get('acc_own'))} | "
                     f"{fmt(r.latency_median_ms, False)} | {'—' if pd.isna(r.get('peak_vram_gb')) else r.peak_vram_gb} |")
    dist = ", ".join(f"{c}: {support.get(c, 0)}" for c in CUES)
    src = gt.source.value_counts().to_dict()
    md = ["# Results\n",
          f"Eval set: {len(gt)} human-labeled images ({dist}); sources: {src}.\n",
          *lines, "",
          "Policies are applied to the saved VLM JSON outputs (no extra model call; ~0 ms). "
          "See `stepsense_vlm/policy.py`.\n"]
    (res_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print("figures ->", fig_dir)


if __name__ == "__main__":
    main()

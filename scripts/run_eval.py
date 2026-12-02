"""Run every enabled system on the labeled eval set and save per-image predictions.

  python scripts/run_eval.py                       # all enabled systems in configs/default.yaml
  python scripts/run_eval.py --only vlm_json_hi    # one system
  python scripts/run_eval.py --mock                # no GPU / no downloads (pipeline test)

Writes results/predictions/<system>.csv (resumable: images already predicted are skipped).
"""

import argparse
import csv
import gc
import json
import sys
from pathlib import Path

import yaml
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stepsense_vlm.systems import build_system  # noqa: E402

FIELDS = ["id", "cue", "latency_ms", "parsed_cue", "json_ok", "parse_method", "n_image_tokens", "n_new_tokens", "raw", "boxes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--only", nargs="*", help="system names to run")
    ap.add_argument("--mock", action="store_true", help="use mock systems (testing)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N images (quick check)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    eval_dir = Path(cfg["paths"]["eval_dir"])
    out_dir = Path(cfg["paths"]["results_dir"]) / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {r["id"]: r for r in csv.DictReader(open(eval_dir / "manifest.csv", encoding="utf-8"))}
    labels = [r for r in csv.DictReader(open(eval_dir / "labels.csv", encoding="utf-8")) if r["cue"] != "EXCLUDE"]
    if args.limit:
        labels = labels[: args.limit]
    print(f"{len(labels)} labeled images")

    systems = cfg["mock_systems"] if args.mock else cfg["systems"]
    systems = [s for s in systems if s.get("enabled", True) and (not args.only or s["name"] in args.only)]

    if args.mock:
        device = "cpu"
    else:
        from stepsense_vlm.systems import get_device
        device = get_device()

    meta = {}
    for entry in systems:
        name = entry["name"]
        path = out_dir / f"{name}.csv"
        done = set()
        if path.exists() and not args.overwrite:
            done = {r["id"] for r in csv.DictReader(open(path, encoding="utf-8"))}
        todo = [r for r in labels if r["id"] not in done]
        if not todo:
            print(f"[{name}] already complete")
            continue
        print(f"[{name}] loading ...")
        system = build_system(entry, device, rules=cfg.get("rules"))

        # warm-up so the first image's latency is not dominated by CUDA kernel compilation
        first = Image.open(eval_dir / manifest[todo[0]["id"]]["file"])
        system.predict(first)

        if not args.mock:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            except ImportError:
                pass

        new_file = not path.exists() or args.overwrite
        try:
            f = open(path, "w" if new_file else "a", newline="", encoding="utf-8")
        except PermissionError:
            sys.exit(f"Cannot write {path}. Is it open in Excel? Close it and run again (finished rows are kept).")
        with f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if new_file:
                w.writeheader()
            for r in tqdm(todo, desc=name):
                img = Image.open(eval_dir / manifest[r["id"]]["file"])
                out = system.predict(img)
                out["id"] = r["id"]
                out["boxes"] = json.dumps(out.get("boxes", []))
                w.writerow(out)
                f.flush()

        if not args.mock:
            try:
                import torch
                if torch.cuda.is_available():
                    meta[name] = {"peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                                  "gpu": torch.cuda.get_device_name(0)}
            except ImportError:
                pass
        del system
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    meta_path = Path(cfg["paths"]["results_dir"]) / "run_meta.json"
    old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    old.update(meta)
    meta_path.write_text(json.dumps(old, indent=2))
    print("done ->", out_dir)


if __name__ == "__main__":
    main()

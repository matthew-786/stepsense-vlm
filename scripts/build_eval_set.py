"""Build the evaluation image set.

Samples a class-balanced subset from a YOLO-format dataset (e.g. the Mendeley
"Obstacles Avoidance Assistance for Visually Impaired" set) and adds your own photos.
Images are copied to data/eval/images/ (longest side <= 1280 px) and listed in manifest.csv.

Example:
  python scripts/build_eval_set.py --dataset_dir "C:/Downloads/obstacles" --own_dir "C:/Photos/stepsense" --per_class 20
"""

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic"}


def find_class_names(root: Path):
    """Read class names from data.yaml / classes.txt / obj.names if present."""
    for name in ("data.yaml", "dataset.yaml"):
        for p in root.rglob(name):
            try:
                import yaml
                d = yaml.safe_load(p.read_text(encoding="utf-8"))
                names = d.get("names")
                if isinstance(names, dict):
                    return {int(k): v for k, v in names.items()}
                if isinstance(names, list):
                    return dict(enumerate(names))
            except Exception:
                pass
    for name in ("classes.txt", "obj.names"):
        for p in root.rglob(name):
            lines = [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            return dict(enumerate(lines))
    return {}


def label_file_for(img: Path, label_index):
    return label_index.get(img.stem)


def save_image(src: Path, dst: Path, max_side=1280):
    if src.suffix.lower() == ".heic":
        try:
            from pillow_heif import register_heif_opener
            register_heif_opener()
        except ImportError:
            sys.exit("HEIC photo found. Run `pip install pillow-heif` or export the photos as JPG.")
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    im.thumbnail((max_side, max_side))
    im.save(dst, "JPEG", quality=92)
    return im.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", type=Path, help="root of a YOLO-format dataset (images + .txt labels)")
    ap.add_argument("--own_dir", type=Path, help="folder with your own photos (all are included)")
    ap.add_argument("--per_class", type=int, default=20, help="images sampled per dataset class")
    ap.add_argument("--out_dir", type=Path, default=Path("data/eval"))
    ap.add_argument("--seed", type=int, default=649)
    ap.add_argument("--dataset_name", default="Mendeley Obstacles Avoidance (CC BY 4.0)")
    args = ap.parse_args()
    if not args.dataset_dir and not args.own_dir:
        sys.exit("Give --dataset_dir and/or --own_dir")

    img_dir = args.out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows, rng = [], random.Random(args.seed)

    if args.dataset_dir:
        root = args.dataset_dir
        names = find_class_names(root)
        label_index = {p.stem: p for p in root.rglob("*.txt") if p.name not in ("classes.txt", "README.txt")}
        by_class = defaultdict(list)
        n_imgs = 0
        for img in sorted(root.rglob("*")):
            if img.suffix.lower() not in IMG_EXT:
                continue
            n_imgs += 1
            lf = label_file_for(img, label_index)
            if lf is None:
                continue
            ids = [int(float(l.split()[0])) for l in lf.read_text().splitlines() if l.strip()]
            if ids:
                by_class[max(set(ids), key=ids.count)].append(img)  # dominant class in the image
        print(f"dataset: {n_imgs} images, {sum(map(len, by_class.values()))} with labels, classes={dict((k, len(v)) for k, v in by_class.items())}")
        for cid, imgs in sorted(by_class.items()):
            for img in rng.sample(imgs, min(args.per_class, len(imgs))):
                rows.append({"source": "dataset", "source_class": names.get(cid, f"class_{cid}"), "src": img})

    if args.own_dir:
        own = sorted(p for p in args.own_dir.rglob("*") if p.suffix.lower() in IMG_EXT)
        print(f"own photos: {len(own)}")
        rows += [{"source": "own", "source_class": "", "src": p} for p in own]

    rng.shuffle(rows)
    with open(args.out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "file", "source", "source_class", "orig_name", "width", "height", "license"])
        w.writeheader()
        for i, r in enumerate(rows):
            iid = f"img_{i:04d}"
            wdt, hgt = save_image(r["src"], img_dir / f"{iid}.jpg")
            w.writerow({"id": iid, "file": f"images/{iid}.jpg", "source": r["source"],
                        "source_class": r["source_class"], "orig_name": r["src"].name, "width": wdt, "height": hgt,
                        "license": args.dataset_name if r["source"] == "dataset" else "own photo (author)"})
    print(f"wrote {len(rows)} images -> {args.out_dir}")


if __name__ == "__main__":
    main()

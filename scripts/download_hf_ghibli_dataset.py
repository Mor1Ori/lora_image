#!/usr/bin/env python3
"""Download the Nechintosh/ghibli dataset into image + sidecar caption files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export HF Ghibli dataset to local files.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="Nechintosh/ghibli",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw/ghibli_hq_v1"),
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="ghibli",
    )
    return parser.parse_args()


def save_row(output_dir: Path, prefix: str, idx: int, image, caption: str) -> None:
    stem = f"{prefix}_{idx + 1:04d}"
    image_path = output_dir / f"{stem}.jpg"
    text_path = output_dir / f"{stem}.txt"

    image = image.convert("RGB")
    image.save(image_path, quality=95)
    text_path.write_text(caption.strip(), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(args.output_dir.glob(f"{args.prefix}_*.jpg"))
    start_idx = len(existing)

    ds = load_dataset(args.dataset, split="train", streaming=True)
    if start_idx > 0:
        ds = ds.skip(start_idx)

    saved = 0
    for offset, row in enumerate(ds, start=start_idx):
        image = row["image"]
        caption = row.get("caption", "") or row.get("text", "") or ""
        save_row(args.output_dir, args.prefix, offset, image, caption)
        saved += 1
        if (offset + 1) % 25 == 0:
            print(f"[saved] {offset + 1}")

    manifest = {
        "dataset": args.dataset,
        "output_dir": str(args.output_dir).replace("\\", "/"),
        "prefix": args.prefix,
        "existing_before_run": start_idx,
        "saved_this_run": saved,
        "total_images_now": start_idx + saved,
    }
    with open(args.output_dir / "_hf_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

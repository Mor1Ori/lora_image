#!/usr/bin/env python3
"""Lightly normalize and enhance captions with a consistent target style phrase."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


STYLE_PREFIX = "ghibli-inspired hand-drawn animated feature film frame"
STYLE_SUFFIX = "whimsical painterly anime style, soft cinematic lighting, richly illustrated scene"
STYLE_MARKER = "ghibli-inspired hand-drawn animated feature film frame"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enhance caption files with a unified style phrase.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/raw/ghibli_hq_v1"),
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="ghibli_*.txt",
    )
    return parser.parse_args()


def clean_caption(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" ,.;")

    replacements = {
        "the princess and the frog": "a princess and a frog",
        "a scene from the animated film castle in the sky": "an animated fantasy film scene",
        "a scene from the anime film kikis delivery service": "an animated fantasy film scene",
        "a scene from the anime film": "an animated film scene",
        "a scene from the animated film": "an animated film scene",
    }
    lowered = text.lower()
    if lowered in replacements:
        text = replacements[lowered]
    else:
        for src, dst in replacements.items():
            if lowered.startswith(src):
                text = dst
                break

    if not text:
        text = "an animated film scene"
    return text


def enhance_caption(text: str) -> str:
    text = clean_caption(text)
    lowered = text.lower()
    if STYLE_MARKER in lowered:
        return text
    return f"{STYLE_PREFIX}, {text}, {STYLE_SUFFIX}"


def main() -> None:
    args = parse_args()
    if not args.input_dir.exists():
        raise SystemExit(f"input dir not found: {args.input_dir}")

    files = sorted(args.input_dir.glob(args.pattern))
    if not files:
        raise SystemExit(f"no caption files matched: {args.input_dir / args.pattern}")

    manifest_path = args.input_dir / "_caption_enhancement_manifest.jsonl"
    changed = 0
    skipped = 0

    with open(manifest_path, "w", encoding="utf-8") as manifest:
        for path in files:
            original = path.read_text(encoding="utf-8").strip()
            enhanced = enhance_caption(original)
            if enhanced == original:
                skipped += 1
                status = "skipped"
            else:
                path.write_text(enhanced + "\n", encoding="utf-8")
                changed += 1
                status = "updated"

            manifest.write(
                json.dumps(
                    {
                        "file": str(path).replace("\\", "/"),
                        "status": status,
                        "original": original,
                        "enhanced": enhanced,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    summary = {
        "input_dir": str(args.input_dir).replace("\\", "/"),
        "pattern": args.pattern,
        "total_files": len(files),
        "updated": changed,
        "skipped": skipped,
        "manifest": str(manifest_path).replace("\\", "/"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Download a compact Studio Ghibli gallery dataset into the local project layout."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests


DEFAULT_FILMS = [
    "chihiro",
    "mononoke",
    "totoro",
    "majo",
    "ponyo",
    "karigurashi",
    "kokurikozaka",
    "kazetachinu",
    "kaguyahime",
    "porco",
    "omoide",
    "umi",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Ghibli gallery images.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw/ghibli_hq_v1"),
    )
    parser.add_argument(
        "--max-index",
        type=int,
        default=60,
        help="Try image indices from 001 up to this value for each film.",
    )
    parser.add_argument(
        "--sleep-sec",
        type=float,
        default=0.15,
        help="Pause between requests to avoid hammering the source site.",
    )
    return parser.parse_args()


def build_caption(film_slug: str, index: int) -> str:
    return (
        f"a studio ghibli animation film still, {film_slug} scene, "
        f"hand-drawn anime movie frame, whimsical fantasy style, image {index:03d}"
    )


def download_one(
    session: requests.Session,
    film_slug: str,
    index: int,
    output_dir: Path,
) -> bool:
    image_name = f"{film_slug}{index:03d}.jpg"
    url = f"https://www.ghibli.jp/gallery/{image_name}"
    headers = {"Referer": f"https://www.ghibli.jp/works/{film_slug}/#frame"}
    response = session.get(url, headers=headers, timeout=30)
    if response.status_code != 200 or "image" not in response.headers.get("Content-Type", ""):
        return False

    stem = f"{film_slug}_{index:03d}"
    image_path = output_dir / f"{stem}.jpg"
    text_path = output_dir / f"{stem}.txt"
    image_path.write_bytes(response.content)
    text_path.write_text(build_caption(film_slug, index), encoding="utf-8")
    return True


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    manifest: list[dict] = []
    total_downloaded = 0

    for film_slug in DEFAULT_FILMS:
        film_downloaded = 0
        consecutive_misses = 0

        for index in range(1, args.max_index + 1):
            ok = download_one(session, film_slug, index, args.output_dir)
            if ok:
                film_downloaded += 1
                total_downloaded += 1
                consecutive_misses = 0
                manifest.append(
                    {
                        "film_slug": film_slug,
                        "index": index,
                        "image": f"{film_slug}_{index:03d}.jpg",
                        "caption": f"{film_slug}_{index:03d}.txt",
                    }
                )
                print(f"[ok] {film_slug} {index:03d}")
            else:
                consecutive_misses += 1
                print(f"[skip] {film_slug} {index:03d}")

            time.sleep(args.sleep_sec)

            if film_downloaded > 0 and consecutive_misses >= 3:
                break

        print(f"[film] {film_slug}: downloaded {film_downloaded}")

    summary = {
        "source": "https://www.ghibli.jp/gallery/",
        "films": DEFAULT_FILMS,
        "total_downloaded": total_downloaded,
        "output_dir": str(args.output_dir).replace("\\", "/"),
        "items": manifest,
    }
    with open(args.output_dir / "_manifest.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k != "items"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

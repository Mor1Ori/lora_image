"""Download pinned, resumable safetensors for the optional image bases."""
import argparse

from scripts.base_models import EXTRA, checkpoint
from scripts.prepare_local_sd15 import MIB, download_ranges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(EXTRA), help="Default: prepare both models")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    for key in [args.model] if args.model else EXTRA:
        entry = EXTRA[key]
        url = f"https://www.modelscope.cn/models/{entry['model_id']}/resolve/{entry['revision']}/{entry['file']}"
        print(f"Preparing {key}", flush=True)
        download_ranges(checkpoint(key).parent, entry["file"], entry["size"], entry["sha256"],
                        endpoint=None, source_url=url, chunk_size=8*MIB, workers=args.workers,
                        retries=6, timeout=65, reuse_prefix=False, clean_chunks=True)
        print(f"Verified {key}: {entry['sha256']}", flush=True)


if __name__ == "__main__":
    main()

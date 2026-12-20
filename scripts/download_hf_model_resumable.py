#!/usr/bin/env python3
import argparse
import os
import sys
import time

from huggingface_hub import HfApi, hf_hub_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a Hugging Face model repo with retries and resume support."
    )
    parser.add_argument("--repo-id", required=True, help="Hugging Face repo id, e.g. danbrown/Counterfeit-v3-0")
    parser.add_argument("--cache-dir", default="artifacts/hf_cache", help="Target Hugging Face cache directory")
    parser.add_argument("--endpoint", default=None, help="Optional HF endpoint, e.g. https://hf-mirror.com")
    parser.add_argument("--etag-timeout", type=float, default=120, help="Timeout for metadata requests")
    parser.add_argument("--max-retries", type=int, default=5, help="Retries per file")
    parser.add_argument("--retry-sleep", type=float, default=10, help="Base retry sleep in seconds")
    parser.add_argument(
        "--allow-pattern",
        action="append",
        default=None,
        help="Optional allow pattern for filtering files. Can be passed multiple times.",
    )
    parser.add_argument(
        "--ignore-pattern",
        action="append",
        default=None,
        help="Optional ignore pattern for filtering files. Can be passed multiple times.",
    )
    return parser.parse_args()


def should_keep(path: str, allow_patterns: list[str] | None, ignore_patterns: list[str] | None) -> bool:
    import fnmatch

    if allow_patterns:
        if not any(fnmatch.fnmatch(path, pattern) for pattern in allow_patterns):
            return False
    if ignore_patterns:
        if any(fnmatch.fnmatch(path, pattern) for pattern in ignore_patterns):
            return False
    return True


def main() -> int:
    args = parse_args()
    endpoint = args.endpoint or os.environ.get("HF_ENDPOINT")

    api = HfApi(endpoint=endpoint)
    files = api.list_repo_files(args.repo_id)
    files = [
        path
        for path in files
        if should_keep(path, args.allow_pattern, args.ignore_pattern)
    ]

    if not files:
        print("No files matched the requested filters.", file=sys.stderr)
        return 1

    print(f"Repo: {args.repo_id}")
    print(f"Endpoint: {endpoint or 'https://huggingface.co'}")
    print(f"Files to download: {len(files)}")

    for idx, filename in enumerate(files, start=1):
        print(f"[{idx}/{len(files)}] downloading {filename}", flush=True)
        last_error = None
        for attempt in range(1, args.max_retries + 1):
            try:
                path = hf_hub_download(
                    repo_id=args.repo_id,
                    filename=filename,
                    cache_dir=args.cache_dir,
                    endpoint=endpoint,
                    etag_timeout=args.etag_timeout,
                    resume_download=True,
                    local_files_only=False,
                    force_download=False,
                )
                size = os.path.getsize(path) if os.path.exists(path) else -1
                print(f"  ok attempt={attempt} size={size} path={path}", flush=True)
                last_error = None
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                print(
                    f"  failed attempt={attempt}: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                if attempt < args.max_retries:
                    time.sleep(min(args.retry_sleep * attempt, 30))
        if last_error is not None:
            print(f"Download aborted on {filename}", file=sys.stderr)
            raise last_error

    print("All files downloaded successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

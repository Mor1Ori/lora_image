#!/usr/bin/env python3
"""Restore only the pinned SD1.5 fp16 components needed for local inference."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "artifacts/hf_cache"))
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
import requests

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
MODEL_DIR = PROJECT_ROOT / "artifacts/hf_cache/local_models/sd15_fp16"
OFFICIAL_ENDPOINT = "https://huggingface.co"
MIB = 1024 * 1024
FILES = [
    "model_index.json", "feature_extractor/preprocessor_config.json",
    "scheduler/scheduler_config.json", "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json", "text_encoder/config.json", "unet/config.json",
    "vae/config.json", "text_encoder/model.fp16.safetensors",
    "vae/diffusion_pytorch_model.fp16.safetensors",
    "unet/diffusion_pytorch_model.fp16.safetensors",
]


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def expected_sha256(entry) -> str | None:
    lfs = entry.lfs
    value = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
    return str(value).lower() if value else None


def chunk_length(index: int, size: int, chunk_size: int) -> int:
    return min(chunk_size, size - index * chunk_size)


def reuse_hf_prefix(
    output: Path, name: str, expected: str, size: int, chunk_size: int, cache: Path
) -> int:
    """Import complete chunks only; retain the original HF partial download."""
    relative = Path(name)
    source = (
        output / ".cache/huggingface/download" / relative.parent
        / f"{relative.name}.{expected}.incomplete"
    )
    if not source.is_file():
        return 0
    available = min(source.stat().st_size, size)
    imported = 0
    with source.open("rb") as stream:
        for index in range((size + chunk_size - 1) // chunk_size):
            length = chunk_length(index, size, chunk_size)
            start = index * chunk_size
            if start + length > available:
                break
            target = cache / f"{index:08d}.chunk"
            if target.is_file() and target.stat().st_size == length:
                continue
            stream.seek(start)
            data = stream.read(length)
            if len(data) != length:
                raise RuntimeError(f"HF partial download changed while importing: {source}")
            temporary = target.with_suffix(".importing")
            with temporary.open("wb") as destination:
                destination.write(data)
                destination.flush()
                os.fsync(destination.fileno())
            os.replace(temporary, target)
            imported += 1
    print(f"  reused {imported} complete chunks from HF partial download", flush=True)
    return imported


def download_ranges(
    output: Path, name: str, size: int, expected: str, *, endpoint: str | None,
    chunk_size: int, workers: int, retries: int, timeout: float,
    no_proxy: bool = False, reuse_prefix: bool = True, source_url: str | None = None,
    clean_chunks: bool = False,
) -> Path:
    """Download validated HTTP ranges, then verify and atomically publish a file."""
    if not re.fullmatch(r"[a-fA-F0-9]{64}", expected):
        raise ValueError(f"Official SHA256 metadata is required for range download: {name}")
    expected = expected.lower()
    destination = output / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size == size and sha256(destination) == expected:
        print("  existing file matches official SHA256", flush=True)
        return destination

    cache = (
        output / ".cache/range_download" / Path(name).parent
        / f"{Path(name).name}.{expected}.{chunk_size}"
    )
    cache.mkdir(parents=True, exist_ok=True)
    if reuse_prefix:
        reuse_hf_prefix(output, name, expected, size, chunk_size, cache)
    count = (size + chunk_size - 1) // chunk_size
    pending = []
    for index in range(count):
        part = cache / f"{index:08d}.chunk"
        if not part.is_file() or part.stat().st_size != chunk_length(index, size, chunk_size):
            pending.append(index)
    print(
        f"  ranges: {count - len(pending)}/{count} cached; "
        f"{chunk_size // MIB} MiB/chunk, {workers} workers, no_proxy={no_proxy}",
        flush=True,
    )
    url = source_url or hf_hub_url(MODEL_ID, name, revision=REVISION, endpoint=endpoint)
    local = threading.local()

    def fetch(index: int) -> None:
        if not hasattr(local, "session"):
            local.session = requests.Session()
            # This setting is scoped to this worker's requests, never system settings.
            local.session.trust_env = not no_proxy
        start = index * chunk_size
        length = chunk_length(index, size, chunk_size)
        end = start + length - 1
        target = cache / f"{index:08d}.chunk"
        temporary = target.with_suffix(".downloading")
        for attempt in range(1, retries + 1):
            try:
                with local.session.get(
                    url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                    stream=True, timeout=(min(30.0, timeout), timeout),
                ) as response:
                    if response.status_code != 206:
                        raise RuntimeError(f"Expected HTTP 206, received {response.status_code}")
                    content_range = response.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range.strip())
                    if not match or tuple(map(int, match.groups())) != (start, end, size):
                        raise RuntimeError(f"Unexpected Content-Range: {content_range!r}")
                    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                        raise RuntimeError("Compressed range responses cannot be safely assembled")
                    content_length = response.headers.get("Content-Length")
                    if content_length is not None and int(content_length) != length:
                        raise RuntimeError(f"Unexpected Content-Length: {content_length}")
                    received = 0
                    with temporary.open("wb") as stream:
                        for data in response.iter_content(chunk_size=256 * 1024):
                            if not data:
                                continue
                            received += len(data)
                            if received > length:
                                raise RuntimeError("Range response exceeded requested length")
                            stream.write(data)
                        if received != length:
                            raise RuntimeError(f"Incomplete chunk: {received}/{length} bytes")
                        stream.flush()
                        os.fsync(stream.fileno())
                os.replace(temporary, target)
                return
            except Exception as error:
                print(
                    f"  chunk {index + 1}/{count}, attempt {attempt}/{retries}: "
                    f"{type(error).__name__}: {error}", flush=True,
                )
                if attempt == retries:
                    raise RuntimeError(f"Failed downloading range {start}-{end} for {name}") from error
                time.sleep(min(2 ** (attempt - 1), 10))

    executor = ThreadPoolExecutor(max_workers=workers)
    futures = []
    try:
        futures = [executor.submit(fetch, index) for index in pending]
        completed = count - len(pending)
        for future in as_completed(futures):
            future.result()
            completed += 1
            if completed % 8 == 0 or completed == count:
                print(f"  ranges complete: {completed}/{count}", flush=True)
    except BaseException:
        for future in futures:
            future.cancel()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    assembled = destination.with_name(destination.name + ".range-assembling")
    digest = hashlib.sha256()
    written = 0
    with assembled.open("wb") as stream:
        for index in range(count):
            part = cache / f"{index:08d}.chunk"
            length = chunk_length(index, size, chunk_size)
            if part.stat().st_size != length:
                raise RuntimeError(f"Cached chunk changed before assembly: {part}")
            with part.open("rb") as source:
                for data in iter(lambda: source.read(MIB), b""):
                    stream.write(data)
                    digest.update(data)
                    written += len(data)
        stream.flush()
        os.fsync(stream.fileno())
    if written != size or digest.hexdigest() != expected:
        raise RuntimeError(
            f"Final size/SHA256 mismatch for {name}; existing destination was preserved. "
            f"Inspect or clear only this chunk cache before retrying: {cache}"
        )
    os.replace(assembled, destination)
    if clean_chunks:
        for index in range(count):
            (cache / f"{index:08d}.chunk").unlink(missing_ok=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--endpoint", default=None)
    parser.add_argument("--chunk-size-mib", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-retries", type=int, default=5)
    parser.add_argument("--range-threshold-mib", type=int, default=32)
    parser.add_argument("--request-timeout", type=float, default=60)
    parser.add_argument("--no-proxy", action="store_true", help="Bypass proxies for range requests only")
    parser.add_argument("--no-reuse-hf-prefix", action="store_true")
    args = parser.parse_args()
    if min(args.chunk_size_mib, args.workers, args.chunk_retries, args.range_threshold_mib) < 1:
        parser.error("chunk size, workers, retries, and range threshold must be positive")
    if args.request_timeout <= 0:
        parser.error("request timeout must be positive")
    output = args.output_dir.resolve()
    # Download mirrors never supply the integrity reference for the final weights.
    info = HfApi(endpoint=OFFICIAL_ENDPOINT).model_info(
        MODEL_ID, revision=REVISION, files_metadata=True
    )
    metadata = {entry.rfilename: entry for entry in info.siblings}
    total = sum(metadata[name].size or 0 for name in FILES)
    print(f"Model: {MODEL_ID}\nRevision: {REVISION}\nFiles: {len(FILES)} ({total:,} bytes)\nDestination: {output}", flush=True)
    records = []
    for index, name in enumerate(FILES, 1):
        entry = metadata[name]
        print(f"[{index}/{len(FILES)}] {name} ({entry.size:,} bytes)", flush=True)
        expected = expected_sha256(entry)
        if entry.size > args.range_threshold_mib * MIB:
            if not expected:
                raise RuntimeError(f"Official SHA256 metadata missing for {name}")
            downloaded = download_ranges(
                output, name, entry.size, expected, endpoint=args.endpoint,
                chunk_size=args.chunk_size_mib * MIB, workers=args.workers,
                retries=args.chunk_retries, timeout=args.request_timeout,
                no_proxy=args.no_proxy, reuse_prefix=not args.no_reuse_hf_prefix,
            )
            records.append({"file": name, "bytes": entry.size, "sha256": expected})
            print(f"  verified {name}", flush=True)
            continue
        for attempt in range(1, 4):
            try:
                downloaded = Path(hf_hub_download(
                    MODEL_ID, name, revision=REVISION, local_dir=output,
                    endpoint=args.endpoint, etag_timeout=30,
                    resume_download=True,
                ))
                if downloaded.stat().st_size != entry.size:
                    raise RuntimeError(f"Unexpected file size: {name}")
                digest = sha256(downloaded)
                if expected and digest != expected:
                    raise RuntimeError(f"SHA256 mismatch: {name}")
                records.append({"file": name, "bytes": entry.size, "sha256": digest})
                print(f"  verified {name}", flush=True)
                break
            except Exception as error:
                print(f"  attempt {attempt}/3 failed: {type(error).__name__}: {error}", flush=True)
                if attempt == 3:
                    raise
                time.sleep(5 * attempt)
    manifest = {
        "model_id": MODEL_ID, "revision": REVISION,
        "purpose": "SD1.5 local fp16 inference; safety checker weights are not included",
        "files": records, "total_bytes": total,
    }
    (output / "download_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("All required components verified.", flush=True)


if __name__ == "__main__":
    main()

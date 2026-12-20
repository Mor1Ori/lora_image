"""Install the pinned SD 1.5 ink LoRA via ModelScope."""
from scripts.prepare_local_sd15 import MIB, download_ranges
from scripts.style_adapters import INK_FILE, INK_REPO, INK_REV, INK_SHA, INK_SIZE


if __name__ == "__main__":
    url = f"https://www.modelscope.cn/models/{INK_REPO}/resolve/{INK_REV}/{INK_FILE.name}"
    download_ranges(INK_FILE.parent, INK_FILE.name, INK_SIZE, INK_SHA,
                    endpoint=None, source_url=url, chunk_size=8*MIB, workers=4,
                    retries=5, timeout=60, reuse_prefix=False, clean_chunks=True)
    print("Verified", INK_FILE, INK_SHA)

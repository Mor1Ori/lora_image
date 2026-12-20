"""Download GHIBLI_Background locally for SD 1.5 comparisons."""
from scripts.prepare_local_sd15 import MIB, download_ranges
from scripts.style_adapters import BG_FILE, BG_REPO, BG_REV, BG_SHA, BG_SIZE


if __name__ == "__main__":
    url = f"https://www.modelscope.cn/models/{BG_REPO}/resolve/{BG_REV}/{BG_FILE.name}"
    download_ranges(BG_FILE.parent, BG_FILE.name, BG_SIZE, BG_SHA,
                    endpoint=None, source_url=url, chunk_size=8*MIB, workers=4,
                    retries=5, timeout=60, reuse_prefix=False, clean_chunks=True)
    print("Verified", BG_FILE, BG_SHA)

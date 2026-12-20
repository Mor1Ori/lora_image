"""Launch the local API and its GPU worker with python -m backend."""
import json
import time
from urllib.request import build_opener, ProxyHandler
import webbrowser


def open_studio(url: str, attempts: int = 1) -> bool:
    client = build_opener(ProxyHandler({}))
    for _ in range(attempts):
        try:
            with client.open(url + "/openapi.json", timeout=0.6) as response:
                spec = json.load(response)
            if "/jobs/{job_id}/blind" in spec["paths"]:
                webbrowser.open(url)
                return True
        except (OSError, ValueError, KeyError):
            if attempts > 1:
                time.sleep(0.3)
    return False


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from threading import Thread
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="Open the studio in the default browser")
    args = parser.parse_args()
    if args.open:
        if not (Path(__file__).resolve().parents[1] / "frontend/dist/index.html").is_file():
            parser.error("Build the UI first: cd frontend && npm ci && npm run build")
        url = f"http://127.0.0.1:{args.port}"
        if open_studio(url):
            raise SystemExit(0)
        Thread(target=open_studio, args=(url, 30), daemon=True).start()
    uvicorn.run("backend.api:app", host="127.0.0.1", port=args.port)

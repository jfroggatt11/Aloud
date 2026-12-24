"""Serve the phone speed test at http://localhost:8766 (this Mac only; the phone connects over USB).

    uv run python tools/export_onnx.py          # once: make the models
    uv run python tools/phone_test/serve.py
    adb reverse tcp:8766 tcp:8766               # phone plugged in, USB debugging on

Then open http://localhost:8766 in Chrome on the phone. Recordings stay in the page.
The engine (ONNX Runtime Web) is downloaded once and checked against the hashes below.
"""

import hashlib
import shutil
import sys
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from aloud.config import CACHE_DIR

PORT = 8766
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = CACHE_DIR / "onnx"
ORT_VERSION = "1.31.1"
ORT_DIR = CACHE_DIR / f"ort-web-{ORT_VERSION}"
ORT_FILES = {
    "ort.wasm.bundle.min.mjs": "51bd7168175767324ab0acfcfc4ca94a096a3826e3ebac9ccc4f195eb865f8dd",
    "ort.webgpu.bundle.min.mjs": "c90275ffcd0e74e8929f527840ce9339399bfd45f11a74887e4b81a893907b70",
    "ort-wasm-simd-threaded.wasm": "4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d",
    "ort-wasm-simd-threaded.asyncify.wasm": "ca319e9539cd0f1e291cf56074760121eaf39650f5dbf84b6e52c07f4b2944ec",
}
# The only paths served.
FILES = {
    "/": HERE / "index.html",
    "/worker.js": HERE / "worker.js",
    "/vocab.json": MODELS / "vocab.json",
    "/q8_cpu.onnx": MODELS / "q8_cpu.onnx",
    "/q8_gpu.onnx": MODELS / "q8_gpu.onnx",
    "/sample.wav": ROOT / "eval" / "out" / "passages" / "paola" / "p10_racconto.wav",
    **{f"/ort/{f}": ORT_DIR / f for f in ORT_FILES},
}
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript",
         ".wasm": "application/wasm", ".json": "application/json", ".wav": "audio/wav"}


def fetch_engine() -> None:
    ORT_DIR.mkdir(parents=True, exist_ok=True)
    for name, sha in ORT_FILES.items():
        path = ORT_DIR / name
        if path.exists():
            continue
        print(f"Downloading {name}…", flush=True)
        with urllib.request.urlopen(f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/{name}") as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f"{name}: the download doesn't match the expected hash; not using it")
        path.write_bytes(data)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self, body: bool = True) -> None:
        path = FILES.get(self.path.split("?")[0])
        if path is None or not path.exists():
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", TYPES.get(path.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Cache-Control", "no-cache")
        # Without these two, Chrome doesn't allow the engine to use several cores.
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.end_headers()
        if body:
            with path.open("rb") as f:
                try:
                    shutil.copyfileobj(f, self.wfile, 1 << 20)
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True  # the page was closed mid-download

    def do_HEAD(self) -> None:
        self.do_GET(body=False)

    def log_message(self, *args) -> None:
        pass


if __name__ == "__main__":
    if not all((MODELS / f).exists() for f in ("q8_cpu.onnx", "q8_gpu.onnx", "vocab.json")):
        sys.exit("No converted models yet. Run: uv run python tools/export_onnx.py")
    fetch_engine()
    print(f"Speed test: http://localhost:{PORT}\nOn the phone (USB): adb reverse tcp:{PORT} tcp:{PORT}, then open the same address.")
    try:
        ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        pass

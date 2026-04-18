"""
Downloads ArcFace ONNX models from the InsightFace OneDrive mirror.
Run once:  python scripts/download_models.py
"""
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "ml" / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

# InsightFace hosts buffalo_l (SCRFD-10G + ArcFace W600K-R50) as a zip
# This is the official OneDrive CDN link used by the insightface package itself
BUFFALO_L_URL = (
    "https://drive.google.com/uc?export=download&id=1qXsQJ8ZT42_xSmWIYy85IcidpiZudOCB"
)

# Alternative: direct model files from HuggingFace (public mirror)
SCRFD_URL = "https://huggingface.co/minchul/cvlface_adaface_ir50_webface4m/resolve/main/scrfd_10g_bnkps.onnx"

MODELS = {
    "scrfd_10g.onnx": (
        "https://github.com/nttstar/insightface-resources/raw/master/scrfd/models/scrfd_10g_bnkps.onnx"
    ),
    "arcface_w600k_r50.onnx": (
        "https://github.com/leondgarse/Keras_insightface/releases/download/v1.0.0/W600K-R50.onnx"
    ),
}


def download(url: str, dest: Path):
    if dest.exists():
        print(f"  Already exists: {dest.name}")
        return
    print(f"  Downloading {dest.name} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        chunk = 1024 * 256
        while True:
            data = resp.read(chunk)
            if not data:
                break
            f.write(data)
            downloaded += len(data)
            if total:
                pct = downloaded / total * 100
                print(f"\r    {pct:.1f}%", end="", flush=True)
    print(f"\r  Done: {dest.name} ({downloaded / 1e6:.1f} MB)")


if __name__ == "__main__":
    print(f"[DownloadModels] Target directory: {WEIGHTS_DIR}")
    for fname, url in MODELS.items():
        try:
            download(url, WEIGHTS_DIR / fname)
        except Exception as e:
            print(f"  FAILED {fname}: {e}")
            sys.exit(1)
    print("[DownloadModels] All models ready.")

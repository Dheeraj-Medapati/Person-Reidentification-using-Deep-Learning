"""
Download the InsightFace buffalo_l model pack (RetinaFace + ArcFace).

Models are saved to ~/.insightface/models/buffalo_l/ which is the
default lookup path for InsightFace's FaceAnalysis.

The buffalo_l pack contains:
  - det_10g.onnx       (RetinaFace detection, ~16MB)
  - w600k_r50.onnx     (ArcFace recognition, ~166MB)
  (plus optional age/gender models)
"""

import os
import sys
import zipfile
import requests
from pathlib import Path
from tqdm import tqdm

# buffalo_l model pack URL (official InsightFace release)
MODEL_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"

MODELS_ROOT = Path(os.path.expanduser("~/.insightface/models"))
MODEL_DIR = MODELS_ROOT / "buffalo_l"
ZIP_PATH = MODELS_ROOT / "buffalo_l.zip"


def download_file(url: str, dest: Path):
    """Download a file with progress bar."""
    print(f"Downloading: {url}")
    print(f"Saving to:   {dest}")
    
    resp = requests.get(url, stream=True)
    resp.raise_for_status()
    
    total = int(resp.headers.get("content-length", 0))
    
    dest.parent.mkdir(parents=True, exist_ok=True)
    
    with open(dest, "wb") as f:
        with tqdm(total=total, unit="B", unit_scale=True, desc="Downloading") as bar:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))
    
    print(f"Download complete: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def main():
    if MODEL_DIR.exists() and any(MODEL_DIR.glob("*.onnx")):
        onnx_files = list(MODEL_DIR.glob("*.onnx"))
        print(f"Models already exist at {MODEL_DIR}")
        print(f"  Found {len(onnx_files)} ONNX files: {[f.name for f in onnx_files]}")
        return
    
    # Download
    download_file(MODEL_URL, ZIP_PATH)
    
    # Extract
    print(f"Extracting to {MODELS_ROOT} ...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(MODELS_ROOT)
    
    # Verify
    onnx_files = list(MODEL_DIR.glob("*.onnx"))
    print(f"Extracted {len(onnx_files)} ONNX files:")
    for f in sorted(onnx_files):
        print(f"  {f.name} ({f.stat().st_size / 1e6:.1f} MB)")
    
    # Cleanup zip
    ZIP_PATH.unlink()
    print("Cleaned up zip file.")
    print("Done!")


if __name__ == "__main__":
    main()

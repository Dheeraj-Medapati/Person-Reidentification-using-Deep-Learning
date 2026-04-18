"""
YOLO detector fine-tuning script (optional / offline use).

Fine-tunes YOLOv8 on a custom dataset of CCTV person annotations.
This is optional — the pre-trained YOLOv8n weights shipped with the
project work well out of the box.  Use this only if you have labelled
data specific to your CCTV environment and want to improve detection.

COCO-format annotation dataset structure expected:
    data/yolo_dataset/
      images/
        train/   *.jpg / *.png
        val/     *.jpg / *.png
      labels/
        train/   *.txt  (YOLO format: class cx cy w h, normalised)
        val/     *.txt
      dataset.yaml  (Ultralytics dataset config)

Usage:
    python -m ml.training.train_detector  \\
        --data data/yolo_dataset/dataset.yaml \\
        --epochs 10 --imgsz 640 --batch 16
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def train_yolo(
    data_yaml: str,
    model_path: str = "yolov8n.pt",
    epochs: int = 10,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "auto",
    project: str | None = None,
    name: str = "cctv_finetune",
) -> dict:
    """
    Fine-tune YOLOv8 on a custom CCTV dataset.

    Args:
        data_yaml:   Path to Ultralytics-format dataset.yaml.
        model_path:  Starting checkpoint (default: yolov8n.pt shipped with repo).
        epochs:      Number of training epochs.
        imgsz:       Input resolution (square).
        batch:       Batch size per GPU.
        device:      Training device: "auto", "cpu", "0", "0,1", etc.
        project:     Output directory for runs (default: ml/runs/detect).
        name:        Run subdirectory name.

    Returns:
        Dict with training results / paths.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        raise ImportError("ultralytics is required: pip install ultralytics")

    # Resolve default output location inside the project
    if project is None:
        project = str(PROJECT_ROOT / "ml" / "runs" / "detect")

    # Allow relative or absolute model path
    model_abs = Path(model_path)
    if not model_abs.is_absolute():
        # Try the project root first, then the standard YOLOv8 cache
        candidate = PROJECT_ROOT / model_path
        if candidate.exists():
            model_abs = candidate

    print(f"[YOLO-train] Starting fine-tune")
    print(f"  Model  : {model_abs}")
    print(f"  Data   : {data_yaml}")
    print(f"  Epochs : {epochs}")
    print(f"  Imgsz  : {imgsz}")
    print(f"  Device : {device}")

    model = YOLO(str(model_abs))
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        exist_ok=True,
        verbose=True,
    )

    # Locate best weights
    best_weights = Path(project) / name / "weights" / "best.pt"

    summary = {
        "status": "success",
        "epochs": epochs,
        "project": project,
        "name": name,
        "best_weights": str(best_weights) if best_weights.exists() else None,
        "data_yaml": data_yaml,
    }
    print(f"[YOLO-train] Done — best weights: {summary['best_weights']}")
    return summary


# ── CLI ─────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune YOLOv8 on CCTV person data")
    p.add_argument("--data", required=True, help="Path to dataset.yaml")
    p.add_argument("--model", default=str(PROJECT_ROOT / "yolov8n.pt"),
                   help="Starting checkpoint (default: yolov8n.pt)")
    p.add_argument("--epochs", type=int, default=10, help="Training epochs")
    p.add_argument("--imgsz", type=int, default=640, help="Input image size")
    p.add_argument("--batch", type=int, default=16, help="Batch size")
    p.add_argument("--device", default="auto", help='Device: "auto", "cpu", "0"')
    p.add_argument("--name", default="cctv_finetune", help="Run name")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    import json
    result = train_yolo(
        data_yaml=args.data,
        model_path=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
    )
    print(json.dumps(result, indent=2, default=str))

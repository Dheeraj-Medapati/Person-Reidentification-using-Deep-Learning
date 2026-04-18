import numpy as np
import torch
from ultralytics import YOLO


class YOLODetector:
    """Wraps YOLOv8 to detect persons (COCO class 0) in a frame."""

    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.80):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(model_path)
        self.confidence = confidence
        print(f"[YOLO] Using device: {self.device}")

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Returns a list of person detections.
        Each dict: {"bbox": [x1,y1,x2,y2], "confidence": float}
        """
        results = self.model(
            frame,
            classes=[0],
            conf=self.confidence,
            verbose=False,
            device=self.device,
        )
        detections = []
        for result in results:
            for box in result.boxes:
                try:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    detections.append({
                        "bbox": [x1, y1, x2, y2],
                        "confidence": float(box.conf[0]),
                    })
                except (IndexError, ValueError) as e:
                    # Skip malformed boxes
                    continue
        return detections

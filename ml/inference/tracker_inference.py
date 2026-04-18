import numpy as np
import torch
from deep_sort_realtime.deepsort_tracker import DeepSort


class DeepSortTracker:
    """Wraps DeepSORT to maintain stable person IDs across frames."""

    def __init__(self, max_age: int = 30, nn_budget: int = 100):
        use_gpu = torch.cuda.is_available()
        self.tracker = DeepSort(
            max_age=max_age,
            nn_budget=nn_budget,
            embedder="mobilenet",
            embedder_gpu=use_gpu,
        )

    def update(self, frame: np.ndarray, detections: list[dict]) -> list[dict]:
        """
        Takes YOLO detections and returns tracked persons.
        Each dict: {"track_id": str, "bbox": [x1,y1,x2,y2]}
        """
        # DeepSORT expects: ([left, top, w, h], confidence, class)
        bbs = []
        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue  # skip invalid detections
            bbs.append(([x1, y1, w, h], d["confidence"], "person"))

        if not bbs:
            return []

        try:
            tracks = self.tracker.update_tracks(bbs, frame=frame)
        except Exception as e:
            print(f"[Tracker] DeepSORT update error: {e}")
            return []

        results = []
        for t in tracks:
            try:
                if not t.is_confirmed():
                    continue
                ltrb = t.to_ltrb()

                # Validate — reject NaN / Inf coordinates
                if not np.all(np.isfinite(ltrb)):
                    continue

                results.append({
                    "track_id": str(t.track_id),
                    "bbox": list(map(int, ltrb)),
                })
            except Exception:
                # Skip tracks that fail to convert
                continue

        return results

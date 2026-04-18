"""
Face detection + recognition using InsightFace (RetinaFace + ArcFace).

Replaces both:
  - gemini_filter.py (MediaPipe face detection)
  - reid_inference.py (OSNet body-ReID embedding)

Uses the `buffalo_l` model pack which bundles:
  - RetinaFace detector (high-accuracy face detection)
  - ArcFace recognizer (512-dim L2-normalised face embeddings)

The ArcFace embeddings live in the same 512-dim space as the old OSNet
output, so the FAISS index (IndexFlatIP) requires no structural changes —
only a fresh re-index because the feature spaces are incompatible.

Compatible with InsightFace 0.2.x API.
"""

import os
import cv2
import numpy as np
from typing import Optional

# Lazy-loaded singleton (avoids loading heavy ONNX models at import time)
_app = None


def _get_app():
    """Lazy-initialise the InsightFace FaceAnalysis app (singleton)."""
    global _app
    if _app is None:
        from insightface.app import FaceAnalysis

        # InsightFace 0.2.x API: FaceAnalysis(name, root)
        # Models are expected at  root/name/*.onnx
        _app = FaceAnalysis(name="buffalo_l")
        # det_size controls the internal resize for the detector.
        # 640×640 is the default — good trade-off between speed and recall.
        # ctx_id=0 for GPU, ctx_id=-1 for CPU
        _app.prepare(ctx_id=0, det_size=(640, 640))
        print("[InsightFace] Loaded buffalo_l (RetinaFace + ArcFace)")
    return _app


class InsightFaceExtractor:
    """
    Wraps InsightFace's FaceAnalysis to provide:

      • detect_and_embed(crop_bgr)  → full detection result
      • extract_best_face(crop_bgr) → 512-dim ArcFace embedding of best face
      • extract(image_bgr)          → convenience alias (API-compatible with old ReIDExtractor)

    Filtering applied:
      • Face detection confidence ≥ MIN_DET_SCORE
      • Minimum face bounding-box size ≥ MIN_FACE_PX × MIN_FACE_PX
    """

    FEATURE_DIM = 512  # ArcFace output dimension

    # ── Filtering thresholds ──────────────────────────
    MIN_DET_SCORE = 0.60   # reject low-confidence detections
    MIN_FACE_PX   = 20     # reject tiny (distant / blurry) faces

    def __init__(self):
        # Force eager load so any download / init errors surface immediately.
        _get_app()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_and_embed(
        self, crop_bgr: np.ndarray
    ) -> Optional[tuple[np.ndarray, np.ndarray, float]]:
        """
        Detect all faces in `crop_bgr`, return info for the **best** one.

        Returns:
            (face_bbox, embedding, det_score)  — bbox is [x1,y1,x2,y2]
            None  — if no face passes the quality filters.
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return None

        app = _get_app()
        faces = app.get(crop_bgr)

        if not faces:
            return None

        # Filter by minimum score and minimum face size
        valid = []
        for face in faces:
            score = float(face.det_score)
            if score < self.MIN_DET_SCORE:
                continue
            bbox = face.bbox.astype(int)  # [x1, y1, x2, y2]
            fw = bbox[2] - bbox[0]
            fh = bbox[3] - bbox[1]
            if fw < self.MIN_FACE_PX or fh < self.MIN_FACE_PX:
                continue
            valid.append(face)

        if not valid:
            return None

        # Pick the face with highest  det_score × face_area
        best = max(
            valid,
            key=lambda f: float(f.det_score) * max(
                (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), 1
            ),
        )

        embedding = best.normed_embedding  # 512-dim, already L2-normalised
        bbox = best.bbox.astype(int)
        det_score = float(best.det_score)

        return bbox, embedding.astype(np.float32), det_score

    def extract_best_face(self, crop_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        Returns the 512-dim ArcFace embedding of the best face
        in `crop_bgr`, or None if no valid face is found.
        """
        result = self.detect_and_embed(crop_bgr)
        if result is None:
            return None
        _, embedding, _ = result
        return embedding

    def extract(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        """
        API-compatible drop-in for the old ReIDExtractor.extract().
        Returns a 512-dim L2-normalised vector, or None on failure.
        """
        return self.extract_best_face(image_bgr)

    # ------------------------------------------------------------------
    # Helpers used by the pipeline for best-crop selection
    # ------------------------------------------------------------------

    def score_crop(self, crop_bgr: np.ndarray) -> tuple[float, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Score a crop for best-crop selection.

        Returns:
            (quality_score, embedding, face_bbox)
            quality_score = det_score × face_pixel_area  (higher = better)
            Returns (0.0, None, None) if no valid face.
        """
        result = self.detect_and_embed(crop_bgr)
        if result is None:
            return 0.0, None, None
        bbox, embedding, det_score = result
        face_area = max((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), 1)
        quality = det_score * face_area
        return quality, embedding, bbox

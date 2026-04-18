"""
Video ingestion pipeline — ArcFace edition.

Takes a recorded CCTV video file + camera metadata, runs through the full
detect → track → crop → **best-crop selection** → embed → index sequence,
and saves face+bust crops to disk alongside their ArcFace embeddings in the
FAISS store.

Key improvements over the OSNet pipeline:
  • Uses InsightFace (RetinaFace + ArcFace) instead of MediaPipe + OSNet.
  • Best-crop selection: collects up to MAX_CANDIDATES crops per track,
    scores each by det_score × face_area, and indexes only the best one.
  • Face-region cropping: saves a tighter face+bust crop to disk
    (better for visual review and matching accuracy).
"""

import os
import cv2
import time
import sys
import traceback

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from ml.inference.detector_inference import YOLODetector
from ml.inference.tracker_inference import DeepSortTracker
from ml.inference.face_reid import InsightFaceExtractor
from ml.models.embeddings.faiss_index import FaissVectorStore


class IngestionPipeline:
    """
    Processes a pre-recorded CCTV video:
      1. Reads frames (sample every N-th frame for speed)
      2. Detects persons via YOLO
      3. Tracks with DeepSORT
      4. Collects up to MAX_CANDIDATES crops per track
      5. Scores each crop with InsightFace (det_score × face_area)
      6. Indexes only the best crop per track into FAISS
      7. Saves a face+bust crop image to disk
    """

    # MAX_CANDIDATES removed: we now track the single best crop over the entire video.

    def __init__(
        self,
        crops_dir: str = "data/crops",
        frame_skip: int = 5,
        vector_store: FaissVectorStore | None = None,
    ):
        self.detector = YOLODetector()
        self.tracker = DeepSortTracker()
        self.extractor = InsightFaceExtractor()
        self.vector_store = vector_store or FaissVectorStore()
        self.crops_dir = crops_dir
        self.frame_skip = frame_skip

        os.makedirs(self.crops_dir, exist_ok=True)

        # Track IDs we've already indexed (avoid duplicate embeddings per video)
        self._indexed_ids: set[str] = set()

        # Best-crop candidate buffer:
        #   tid → (quality_score, embedding, face_bbox, body_crop, metadata_partial)
        self._candidates: dict[str, tuple] = {}

    def _safe_crop(self, frame, x1, y1, x2, y2):
        """
        Safely extract a crop from a frame with robust bounds checking.
        Returns the crop array or None if invalid.
        """
        h, w = frame.shape[:2]

        # Clamp coordinates to frame bounds
        x1 = max(0, min(int(x1), w - 1))
        y1 = max(0, min(int(y1), h - 1))
        x2 = max(0, min(int(x2), w))
        y2 = max(0, min(int(y2), h))

        # Ensure minimum viable crop dimensions
        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]

        # Validate the crop is usable
        if crop is None or crop.size == 0:
            return None
        if len(crop.shape) < 2:
            return None

        crop_h, crop_w = crop.shape[:2]

        # Skip tiny crops — too small to extract meaningful features
        if crop_h < 60 or crop_w < 40:
            return None

        # Skip flat/horizontal shapes — not a standing person
        if crop_w > 2 * crop_h:
            return None

        return crop

    @staticmethod
    def _face_bust_crop(body_crop, face_bbox):
        """
        Extract a face+bust region from the body crop using the detected
        face bounding box.  The crop includes the face plus ~60% padding
        below (bust area) and ~30% padding on each side for context.

        Returns the sub-crop, or the full body crop if the face bbox is
        unusable.
        """
        h, w = body_crop.shape[:2]
        fx1, fy1, fx2, fy2 = face_bbox
        fw = fx2 - fx1
        fh = fy2 - fy1

        # Add horizontal padding (30% of face width on each side)
        pad_x = int(fw * 0.30)
        # Extend below the face (60% of face height) for bust inclusion
        pad_below = int(fh * 0.60)
        # Small padding above (20% of face height) for forehead
        pad_above = int(fh * 0.20)

        cx1 = max(0, fx1 - pad_x)
        cy1 = max(0, fy1 - pad_above)
        cx2 = min(w, fx2 + pad_x)
        cy2 = min(h, fy2 + pad_below)

        if cx2 <= cx1 or cy2 <= cy1:
            return body_crop

        return body_crop[cy1:cy2, cx1:cx2]

    def _flush_candidate(self, tid: str, camera_id: str, video_basename: str):
        """
        Pick the best candidate for `tid`, index it in FAISS, and save
        the crop to disk.
        """
        best = self._candidates.pop(tid, None)
        if not best:
            return None

        quality, embedding, face_bbox, body_crop, meta_partial = best

        if embedding is None:
            return None

        # Create face+bust crop for saving to disk
        save_crop = self._face_bust_crop(body_crop, face_bbox)

        # Safe video name for filename
        safe_video_name = os.path.splitext(video_basename)[0].replace(" ", "_")

        # Save crop to disk (prevent overwriting other videos with same track IDs)
        crop_filename = (
            f"{camera_id}_{safe_video_name}_{tid}_{int(meta_partial['timestamp_sec'])}s.jpg"
        )
        crop_path = os.path.join(self.crops_dir, crop_filename)
        cv2.imwrite(crop_path, save_crop)

        # Build full metadata
        meta = {
            **meta_partial,
            "crop_path": crop_path,
            "track_id": tid,
            "video_source": video_basename,
            "det_score": round(quality, 2),
        }

        self.vector_store.add(embedding, meta)
        self._indexed_ids.add(tid)

        return crop_path

    def ingest_video(
        self,
        video_path: str,
        camera_id: str,
        location: str,
    ) -> dict:
        """
        Process an entire video file.
        Returns summary: {"frames_processed", "persons_indexed", "crop_paths"}
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_idx = 0
        persons_indexed = 0
        crop_paths: list[str] = []
        skipped_tracks = 0
        skipped_no_face = 0
        video_basename = os.path.basename(video_path)

        # Reset tracker state for each new video
        self.tracker = DeepSortTracker()
        self._indexed_ids.clear()
        self._candidates.clear()

        print(f"[Pipeline] Processing video: {video_basename}")
        print(f"[Pipeline] Total frames: {total_frames}, FPS: {fps:.1f}, "
              f"frame_skip: {self.frame_skip}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Only process every N-th frame for speed
            if frame_idx % self.frame_skip != 0:
                frame_idx += 1
                continue

            timestamp_sec = frame_idx / fps

            # Detect → Track (wrapped for safety)
            try:
                detections = self.detector.detect(frame)
                tracks = self.tracker.update(frame, detections)
            except Exception as e:
                print(f"[Pipeline] Detection/tracking error at frame {frame_idx}: {e}")
                frame_idx += 1
                continue

            for track in tracks:
                try:
                    tid = track["track_id"]

                    # Already indexed — skip
                    if tid in self._indexed_ids:
                        continue

                    x1, y1, x2, y2 = track["bbox"]

                    # Safe crop extraction with full bounds validation
                    crop = self._safe_crop(frame, x1, y1, x2, y2)
                    if crop is None:
                        skipped_tracks += 1
                        continue

                    # ── Best-crop candidate collection ──────────
                    # Score this crop with InsightFace
                    quality, embedding, face_bbox = self.extractor.score_crop(crop)

                    if embedding is None:
                        skipped_no_face += 1
                        continue

                    meta_partial = {
                        "camera_id": camera_id,
                        "location": location,
                        "timestamp_sec": round(timestamp_sec, 2),
                        "frame_idx": frame_idx,
                    }

                    candidate = (quality, embedding, face_bbox, crop.copy(), meta_partial)

                    # Keep the candidate if it's the first one, or if its quality is strictly better.
                    if tid not in self._candidates:
                        self._candidates[tid] = candidate
                    else:
                        if quality > self._candidates[tid][0]:
                            self._candidates[tid] = candidate

                except Exception as e:
                    # A single bad track should never kill the entire pipeline
                    print(f"[Pipeline] Error processing track at frame {frame_idx}: {e}")
                    skipped_tracks += 1
                    continue

            frame_idx += 1

        cap.release()

        # ── Flush remaining candidates that didn't reach MAX_CANDIDATES ──
        remaining_tids = list(self._candidates.keys())
        for tid in remaining_tids:
            try:
                path = self._flush_candidate(tid, camera_id, video_basename)
                if path:
                    persons_indexed += 1
                    crop_paths.append(path)
            except Exception as e:
                print(f"[Pipeline] Error flushing track {tid}: {e}")
                skipped_tracks += 1

        print(f"[Pipeline] Done! Indexed {persons_indexed} persons, "
              f"skipped {skipped_tracks} bad tracks, "
              f"rejected {skipped_no_face} crops (no face visible), "
              f"processed {frame_idx} frames.")

        return {
            "frames_processed": frame_idx,
            "persons_indexed": persons_indexed,
            "crop_paths": crop_paths,
        }

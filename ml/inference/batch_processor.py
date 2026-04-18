"""
Batch video processor for offline (non-API) ingestion of multiple CCTV files.

Useful for processing an entire folder of videos in one shot without using
the FastAPI server.  Progress is printed to stdout.

Usage:
    python -m ml.inference.batch_processor  --videos data/raw_videos/  \\
                                             --camera-id CAM-01 \\
                                             --location "Main Entrance"

Or programmatically:
    from ml.inference.batch_processor import BatchProcessor
    bp = BatchProcessor(camera_id="CAM-01", location="Main Entrance")
    summary = bp.process_directory("data/raw_videos/")
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# ── Ensure project root is importable ──────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ml.inference.pipeline import IngestionPipeline
from ml.models.embeddings.faiss_index import FaissVectorStore

_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv", ".m4v"}


class BatchProcessor:
    """
    Ingest multiple videos into the FAISS index sequentially.

    Args:
        camera_id:  Default camera identifier (can be overridden per file).
        location:   Default location label.
        crops_dir:  Where cropped person images are saved.
        faiss_dir:  Where the FAISS index is persisted.
        frame_skip: Process every Nth frame (higher = faster but less thorough).
    """

    def __init__(
        self,
        camera_id: str = "UNKNOWN",
        location: str = "UNKNOWN",
        crops_dir: str | None = None,
        faiss_dir: str | None = None,
        frame_skip: int = 5,
    ):
        # Resolve defaults relative to project root
        project_root = Path(__file__).resolve().parent.parent.parent
        self.camera_id = camera_id
        self.location = location

        _crops_dir = crops_dir or str(project_root / "data" / "crops")
        _faiss_dir = faiss_dir or str(project_root / "data" / "faiss_index")

        self._store = FaissVectorStore(dimension=512, persist_dir=_faiss_dir)
        self._store.load()  # load existing index if any

        self._pipeline = IngestionPipeline(
            crops_dir=_crops_dir,
            frame_skip=frame_skip,
            vector_store=self._store,
        )

    def process_file(
        self,
        video_path: str,
        camera_id: str | None = None,
        location: str | None = None,
    ) -> dict:
        """
        Ingest a single video file.

        Returns the pipeline summary dict:
            {frames_processed, persons_indexed, crop_paths}
        """
        cam = camera_id or self.camera_id
        loc = location or self.location

        print(f"\n{'='*60}")
        print(f"Processing: {os.path.basename(video_path)}")
        print(f"  Camera  : {cam}")
        print(f"  Location: {loc}")
        print(f"{'='*60}")

        t0 = time.time()
        result = self._pipeline.ingest_video(video_path, cam, loc)
        elapsed = round(time.time() - t0, 1)
        result["elapsed_sec"] = elapsed
        result["video"] = os.path.basename(video_path)

        print(f"  ✅ Done in {elapsed}s — "
              f"{result['persons_indexed']} persons indexed, "
              f"{result['frames_processed']} frames processed")
        return result

    def process_directory(
        self,
        directory: str,
        recursive: bool = False,
    ) -> dict:
        """
        Ingest all supported video files in a directory.

        Args:
            directory:  Path to a folder of video files.
            recursive:  If True, also scan sub-directories.

        Returns:
            Aggregated summary dict with per-file results.
        """
        path = Path(directory)
        if not path.is_dir():
            raise ValueError(f"Not a directory: {directory}")

        pattern = "**/*" if recursive else "*"
        video_files = sorted([
            f for f in path.glob(pattern)
            if f.is_file() and f.suffix.lower() in _VIDEO_EXTENSIONS
        ])

        if not video_files:
            print(f"[BatchProcessor] No supported video files found in {directory}")
            return {"total_files": 0, "files": []}

        print(f"[BatchProcessor] Found {len(video_files)} video(s) in {directory}")
        total_start = time.time()

        file_results = []
        total_persons = 0

        for i, vf in enumerate(video_files, start=1):
            print(f"\n[{i}/{len(video_files)}]", end=" ")
            result = self.process_file(str(vf))
            file_results.append(result)
            total_persons += result.get("persons_indexed", 0)

        # Persist the updated index once after all files
        self._store.save()

        total_elapsed = round(time.time() - total_start, 1)
        summary = {
            "total_files": len(video_files),
            "total_persons_indexed": total_persons,
            "total_elapsed_sec": total_elapsed,
            "faiss_size": self._store.size,
            "files": file_results,
        }
        print(f"\n[BatchProcessor] ✅ Batch complete — "
              f"{total_persons} persons indexed "
              f"across {len(video_files)} videos "
              f"in {total_elapsed}s")
        return summary


# ── CLI entry point ─────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline batch ingestion of CCTV video files"
    )
    parser.add_argument("--videos", required=True,
                        help="Path to a video file or folder of videos")
    parser.add_argument("--camera-id", default="BATCH-CAM",
                        help="Camera identifier (default: BATCH-CAM)")
    parser.add_argument("--location", default="Unknown",
                        help="Physical location label (default: Unknown)")
    parser.add_argument("--frame-skip", type=int, default=5,
                        help="Process every Nth frame (default: 5)")
    parser.add_argument("--recursive", action="store_true",
                        help="Scan sub-directories for videos")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    processor = BatchProcessor(
        camera_id=args.camera_id,
        location=args.location,
        frame_skip=args.frame_skip,
    )

    target = Path(args.videos)
    if target.is_file():
        result = processor.process_file(str(target))
        import json
        print(json.dumps(result, indent=2, default=str))
    elif target.is_dir():
        result = processor.process_directory(str(target), recursive=args.recursive)
        import json
        print(json.dumps(result, indent=2, default=str))
    else:
        print(f"Error: {args.videos} is not a valid file or directory", file=sys.stderr)
        sys.exit(1)

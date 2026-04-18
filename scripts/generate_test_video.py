"""
Generates a short synthetic test video with moving rectangles (simulating persons).
Use this to test the full pipeline without needing real CCTV footage.

Usage:
    python scripts/generate_test_video.py

Output:
    data/test_videos/test_cam01.mp4
    data/test_videos/test_cam02.mp4
"""

import cv2
import numpy as np
import os

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "test_videos")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def generate_video(filename, num_frames=150, width=640, height=480, fps=25):
    """Creates a short video with colored rectangles moving across the frame."""
    path = os.path.join(OUTPUT_DIR, filename)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))

    # Define 2-3 "persons" as colored rectangles with different speeds
    persons = [
        {"x": 50,  "y": 100, "w": 60, "h": 150, "dx": 3, "color": (0, 200, 255)},
        {"x": 400, "y": 150, "w": 55, "h": 140, "dx": -2, "color": (255, 100, 100)},
        {"x": 200, "y": 200, "w": 50, "h": 130, "dx": 1, "color": (100, 255, 100)},
    ]

    for i in range(num_frames):
        # Dark background with slight noise (simulates a hallway)
        frame = np.full((height, width, 3), 40, dtype=np.uint8)
        frame += np.random.randint(0, 10, frame.shape, dtype=np.uint8)

        # Draw a "floor" line
        cv2.line(frame, (0, height - 50), (width, height - 50), (80, 80, 80), 2)

        for p in persons:
            # Move person
            p["x"] += p["dx"]
            if p["x"] <= 0 or p["x"] + p["w"] >= width:
                p["dx"] *= -1  # bounce

            # Draw person rectangle + "head" circle
            cv2.rectangle(frame, (p["x"], p["y"]), (p["x"] + p["w"], p["y"] + p["h"]), p["color"], -1)
            cx = p["x"] + p["w"] // 2
            cv2.circle(frame, (cx, p["y"] - 15), 18, p["color"], -1)

        # Add timestamp text
        ts = f"CAM FEED  {i / fps:05.1f}s"
        cv2.putText(frame, ts, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        writer.write(frame)

    writer.release()
    print(f"  Created: {path}  ({num_frames} frames, {num_frames / fps:.1f}s)")
    return path


if __name__ == "__main__":
    print("Generating test videos...\n")
    
    v1 = generate_video("test_cam01.mp4", num_frames=150)
    v2 = generate_video("test_cam02.mp4", num_frames=100)
    
    print(f"\nDone! You can now test by uploading these videos via the Ingest page:")
    print(f"  Video 1: {v1}   →  Camera ID: CAM-01,  Location: Main Entrance")
    print(f"  Video 2: {v2}   →  Camera ID: CAM-02,  Location: Parking Lot B")
    print(f"\nOr test via curl:")
    print(f'  curl -X POST http://127.0.0.1:8000/api/ingest/ -F "file=@{v1}" -F "camera_id=CAM-01" -F "location=Main Entrance"')

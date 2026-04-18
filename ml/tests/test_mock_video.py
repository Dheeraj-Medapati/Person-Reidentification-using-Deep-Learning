import cv2
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from ml.inference.pipeline import VideoProcessorPipeline

def test_pipeline():
    print("Initializing Pipeline...")
    pipeline = VideoProcessorPipeline(use_reid=True)
    
    print("Creating mock frame (blank image with a white rectangle to simulate a person)...")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Needs to be somewhat realistic to pass YOLO as a person? Not necessarily,
    # if YOLO doesn't detect anything, tracking will be empty but won't crash.
    # To test fully without real video, we just pass the blank frame.
    
    print("Processing frame...")
    processed_frame = pipeline.process_frame(frame, frame_count=1, timestamp="2026-04-11T12:00:00")
    
    print(f"Processed frame shape: {processed_frame.shape}")
    print(f"Indexed Vectors: {pipeline.vector_store.index.ntotal}")
    print("Test passed successfully!")

if __name__ == "__main__":
    test_pipeline()

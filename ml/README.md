# ML Pipeline — AI/Computer Vision

> Model definitions, training pipelines, inference engines, and data processing.

## Structure

| Directory | Purpose |
|-----------|---------|
| `config/` | YAML-based hyperparameters and model configs. Change behavior without changing code. |
| `data/` | Data pipeline: download, preprocess, split, annotate. Raw data is git-ignored. |
| `models/` | Pure model architecture definitions (PyTorch nn.Module). No training logic, no I/O. |
| `models/detector/` | YOLO wrapper — unified interface for person detection. |
| `models/tracker/` | DeepSORT integration — multi-object tracking with appearance features. |
| `models/reid/` | ReID backbone + embedding head — person re-identification model. |
| `models/embeddings/` | FAISS index management and similarity search. |
| `training/` | Training loops, evaluation metrics, experiment tracking (MLflow/W&B). |
| `inference/` | Production-ready inference code. Loads weights, runs models, returns results. |
| `weights/` | Pretrained and fine-tuned model weights (git-ignored, download via script). |
| `notebooks/` | Jupyter experiments. Never imported by production code. |

## Key Models

- **YOLO v8** — Person detection (bounding boxes)
- **DeepSORT** — Multi-object tracking (track IDs across frames)
- **OSNet/ResNet50** — Person re-identification (512-d embeddings)
- **FAISS** — Approximate nearest neighbor search on embeddings

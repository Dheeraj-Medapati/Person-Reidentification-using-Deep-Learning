# 🚀 How to Start the Project

## Prerequisites

- **Python 3.10+** installed
- **Node.js 18+** installed (with npm)
- **NVIDIA GPU** recommended (CUDA-enabled) — CPU works but will be slower

---

## Step 1 — Install Python Dependencies

Open a terminal in the project root folder (`DL project/`):

```bash
pip install -r requirements.txt
```

### PyTorch with CUDA (GPU acceleration)

If you have an NVIDIA GPU, install PyTorch with CUDA support for much faster processing:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

> Without this, PyTorch will default to CPU mode — it still works, just slower.

---

## Step 2 — Install Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

---

## Step 3 — Start the Backend (FastAPI)

From the project root:

```bash
python -m uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

The API server will start at: **http://localhost:8000**

You can view the API docs at: **http://localhost:8000/docs**

---

## Step 4 — Start the Frontend (React + Vite)

Open a **second terminal** and run:

```bash
cd frontend
npm run dev
```

The frontend will start at: **http://localhost:5173**

---

## ✅ You're Done!

Once both servers are running, open **http://localhost:5173** in your browser.

### How to Use

1. **Ingest Videos** — Go to the Ingest page, upload CCTV video files with camera ID and location. The system will:
   - Detect persons with YOLOv8
   - Track them with DeepSORT
   - **Filter out crops without a visible face** (MediaPipe BlazeFace)
   - Extract ReID embeddings (OSNet) and index them in FAISS

2. **Search by Image** — Go to the Search page, upload a photo of a person. The system finds matching appearances across all ingested footage.

---

## Project Structure

```
DL project/
├── backend/           # FastAPI server (API routes, services)
│   └── app/
│       ├── main.py          # Entry point
│       ├── config.py        # Paths & settings
│       ├── api/             # REST endpoints (ingest, search, feedback, retrain)
│       └── services/        # Business logic (pipeline, face filter)
│
├── ml/                # ML pipeline (models, inference)
│   ├── inference/
│   │   ├── pipeline.py           # Video ingestion pipeline
│   │   ├── detector_inference.py # YOLOv8 person detector
│   │   ├── tracker_inference.py  # DeepSORT tracker
│   │   └── reid_inference.py     # OSNet embedding extractor
│   ├── models/
│   │   ├── osnet.py              # OSNet architecture
│   │   └── embeddings/
│   │       └── faiss_index.py    # FAISS vector store
│   └── weights/               # Model weights (auto-downloaded)
│
├── frontend/          # React + Vite UI
├── data/              # Runtime data (auto-created)
│   ├── crops/         # Saved person crop images
│   ├── faiss_index/   # FAISS index + metadata
│   ├── uploads/       # Uploaded video files
│   └── feedback/      # User feedback data
│
└── requirements.txt   # Python dependencies
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Health check |
| `POST` | `/api/ingest/` | Upload + ingest a CCTV video |
| `GET` | `/api/ingest/status/{job_id}` | Check ingestion progress |
| `GET` | `/api/ingest/jobs` | List all ingestion jobs |
| `POST` | `/api/search/` | Search for a person by image |
| `POST` | `/api/feedback/` | Submit match feedback |
| `POST` | `/api/retrain/` | Trigger model retraining |

---

## Troubleshooting

### "Running scripts is disabled on this system" (Windows)
If `npm` commands fail, use `cmd` instead of PowerShell:
```bash
cmd /c "npm run dev"
```

### Models download on first run
The first time you start the backend, OSNet weights (~17MB) will auto-download from HuggingFace. This is normal.

### YOLO model
The YOLOv8 weights (`yolov8n.pt`) are included in the repo. No download needed.

### Face detection model
The BlazeFace model (`ml/weights/blaze_face_short_range.tflite`) is required for the face filter. If missing, download it:
```bash
python -c "import urllib.request; urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite', 'ml/weights/blaze_face_short_range.tflite')"
```

# 👁️ Intelligent Vision: Person Re-Identification & Face Analytics

Welcome to **Intelligent Vision**, a state-of-the-art person re-identification (Re-ID) and tracking system. This project goes beyond simple detection by combining **DeepSORT tracking** with **ArcFace recognition** to identify and remember individuals across multiple video streams.

Whether you're looking to analyze foot traffic, secure an area, or find a specific person in hours of footage, this pipeline handles the heavy lifting with high precision and speed.

---

## 🚀 Key Features

*   **⚡ Real-time Detection & Tracking**: Powered by **YOLOv8** and **DeepSORT**, the system identifies persons and assigns consistent Track IDs across frames.
*   **🧬 ArcFace Recognition**: Uses the industry-standard **InsightFace (ArcFace)** model to extract 512-dimensional facial embeddings, ensuring accurate matching even with changes in lighting or angles.
*   **💎 Best-Crop Selection**: Not all frames are created equal. Our pipeline automatically scores every crop in a track based on detection confidence and facial clarity, indexing only the **single best representation** of a person.
*   **🔍 Rapid FAISS Searching**: All biometric features are stored in a high-performance **FAISS vector database**, allowing for near-instant search results across thousands of records.
*   **🎨 Hybrid Cropping**: Captures "Face + Bust" regions for indexing, providing the perfect balance between facial detail and clothing context for visual verification.
*   **📱 Modern Full-Stack**: A sleek **React** dashboard powered by a high-performance **FastAPI** backend.

---

## 🏗️ Technical Architecture

The system operates as a unified pipeline:
1.  **Ingestion**: Streams video files or camera feeds through a GPU-accelerated processor.
2.  **Detection & Tracking**: YOLOv8 detects humans; DeepSort maintains identity continuity.
3.  **Filtration & Scoring**: InsightFace/RetinaFace scores facial quality.
4.  **Embedding**: ArcFace extracts high-fidelity facial features.
5.  **Indexing**: FAISS stores vectors + metadata (timestamp, location, crop path).

---

## 🛠️ Quick Start

### 1. Prerequisites
- **Python 3.11+**
- **Node.js 18+**
- **NVIDIA GPU** (recommended for real-time performance)

### 2. Setup
```bash
# Clone the repository
git clone https://github.com/oddproblem/Re-id.git
cd Re-id

# Install Python dependencies
pip install -r requirements.txt

# Install Frontend dependencies
cd frontend
npm install
cd ..
```

### 3. Model Weights
Run the download script to fetch the YOLO and InsightFace models:
```bash
python scripts/download_models.py
```

### 4. Run the Application
Start the backend and frontend simultaneously:
```bash
# Terminal 1: Backend
uvicorn backend.app.main:app --reload

# Terminal 2: Frontend
cd frontend
npm run dev
```

---

## 📂 Project Structure

- `backend/`: FastAPI application, database logic, and API routes.
- `frontend/`: React + Vite UI components and dashboard.
- `ml/`: The core ML pipeline (logic for YOLO, DeepSort, and InsightFace).
- `scripts/`: Utility scripts for automation and maintenance.
- `data/`: Local storage for indexed crops and temporary files.

---

## 🤝 Contributing

We welcome contributions! Please feel free to open an issue or submit a pull request.

1.  Fork the Project
2.  Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3.  Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4.  Push to the Branch (`git push origin feature/AmazingFeature`)
5.  Open a Pull Request

---

*Built with ❤️ by the Intelligent Vision Team.*

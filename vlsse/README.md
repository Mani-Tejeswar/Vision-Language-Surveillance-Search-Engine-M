# Vision-Language Surveillance Search Engine (VLSSE)

## Overview
VLSSE is a system that allows you to search CCTV footage using natural language queries like "Person wearing red shirt". It uses YOLOv8 for person detection, OpenAI CLIP for semantic embeddings, and FAISS for fast vector retrieval.

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: You may need to install PyTorch separately depending on your CUDA version.*

2.  **Directory Structure**:
    - `data/videos`: Place your input videos here.
    - `data/crops`: Generated crops will be saved here.
    - `data/indices`: FAISS index and metadata.
    - `src/`: Source code.

## Usage

### Option 1: Using the Dashboard (Recommended)
Run the Streamlit app:
```bash
streamlit run app.py
```
- Open the browser link (usually http://localhost:8501).
- Go to "Ingest Video" in the sidebar to upload and process a video.
- Switch to "Search" to query the database.

### Option 2: Command Line Interface (CLI)

**Process a video**:
```bash
python main.py process "path/to/video.mp4"
```

**Search**:
```bash
python main.py search "person with backpack"
```

## Configuration
Edit `src/config.py` to change settings like:
- `TARGET_FPS`: How many frames to sample per second (default: 2).
- `CONFIDENCE_THRESHOLD`: YOLO detection confidence (default: 0.5).
- `CLIP_MODEL_NAME`: CLIP model version.

## Notes
- The first time you run it, it will download the YOLOv8 and CLIP models. This may take a few minutes.
- Ensure you have `ffmpeg` installed if you plan to use advanced video features (though OpenCV handles basic reading).

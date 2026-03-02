# VLSSE Architecture Flow

The Vision-Language Surveillance Search Engine (VLSSE) follows a multi-stage pipeline architecture designed to ingest video, track individuals, and enable semantic search.

## System Architecture

```mermaid
graph TD
    %% Ingestion Stage
    subgraph Ingestion ["1. Video Ingestion"]
        V[Video File/CCTV Stream] --> VP[VideoProcessor]
        VP --> |Decoding/FPS Control| F[Frames]
    end

    %% Processing Stage
    subgraph Processing ["2. Intelligence Pipeline"]
        F --> PD[PersonDetector - YOLOv8]
        PD --> |Detections| TM[TrackManager - ByteTrack]
        TM --> |Stable Tracks| SC[Save Crop]
        SC --> |Person Crops| EB[Embedder - CLIP]
        EB --> |Visual Embeddings| REID[GlobalReID]
        REID --> |Cross-Camera Matching| IH[Identity Hub]
        SC --> |Temporal Frames| BA[BehaviorAnalyzer - VLM]
    end

    %% Storage Stage
    subgraph Storage ["3. Data Storage"]
        EB --> |Vectors| VI[(VectorIndex - FAISS)]
        IH --> |ID Gallery| IH_Storage[(Identity Storage)]
        BA --> |Action Tags| VI
        SC --> |Images| DS[(Local Disk)]
    end

    %% User Interaction Stage
    subgraph Interaction ["4. Search & UI"]
        UI[Streamlit Dashboard] --> |Text/Image Query| SE[SearchEngine]
        SE --> |Query Embedding| VI
        VI --> |Metadata/Rankings| UI
        UI --> |Audit Logs| GE[GovernanceEngine]
    end
```

## Component Roles

| Component | Tool / Model | Description |
| :--- | :--- | :--- |
| **Detection** | **YOLOv8** | Detects persons in each frame with high accuracy. |
| **Tracking** | **ByteTrack** | Maintains consistent IDs for people as they move through a camera's view. |
| **Embedding** | **OpenAI CLIP** | Converts images and text into a shared multi-modal vector space. |
| **Indexing** | **FAISS** | Facebook AI Similarity Search for lightning-fast vector lookups. |
| **ReID** | **Custom Logic** | Clusters similar embeddings to identify the same person across different videos or times. |
| **Behavior** | **VLM (Vision-LLM)** | Analyzes sequences of crops to tag actions like "walking", "running", or "carrying a bag". |
| **Governance** | **Audit Logging** | Tracks all system actions for privacy and compliance (GDPR/PIPL). |

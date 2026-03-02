import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
VIDEO_DIR = os.path.join(DATA_DIR, "videos")
CROPS_DIR = os.path.join(DATA_DIR, "crops")
INDICES_DIR = os.path.join(DATA_DIR, "indices")

# Ingestion settings
FRAME_SAMPLING_RATE = 2  # Capture 1 frame every X seconds (e.g. 2FPS if video is 30FPS -> every 15 frames)
# Actually, let's make it simpler: save 2 frames per second.
TARGET_FPS = 2

# Detection settings
YOLO_MODEL = "yolov8n.pt"
CONFIDENCE_THRESHOLD = 0.5
CLASS_ID = 0  # 0 is 'person' in COCO dataset

# Embedding settings
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
EMBEDDING_DIM = 512

# VLM Settings
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyCZ29ERHmLAS0AHWKBXXSP3soPTAcr-1Ck") # User provided key
GEMINI_MODEL_NAME = "gemini-1.5-flash"  # Corrected from 2.5

# Privacy Settings
PRIVACY_MODE = True  # Enable/Disable identity masking
BLUR_FACTOR = 25    # Intensity of the blur

# ReID Settings
REID_THRESHOLD = 0.85 # Minimum similarity to consider same person across videos

# Behavior/Temporal Settings
ENABLE_BEHAVIOR_ANALYSIS = True
BEHAVIOR_MIN_FRAMES = 15 # Minimum track length to trigger behavior analysis

# Governance & Trust settings (VLSSE 3.0)
GOVERNANCE_RETENTION_HOURS = 48  # Default retention policy
REQUIRE_AUTH_FOR_UNMASKING = True
LOG_CHAIN_OF_CUSTODY = True
AUDIT_LOG_FILE = os.path.join(DATA_DIR, "audit_log.json")

# Alert Settings
ENABLE_ALERTS = True
SMTP_SERVER = os.getenv("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", 587))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
ALERT_RECIPIENT = os.getenv("ALERT_RECIPIENT", "")
SUSPICIOUS_TAGS = ["running", "hurried", "angry", "loitering", "weapon", "phone"]

# Multi-Camera Settings
MAX_WORKERS = 4

# FAISS settings
INDEX_FILE = os.path.join(INDICES_DIR, "vlsse.index")
METADATA_FILE = os.path.join(INDICES_DIR, "metadata.json")
GALLERY_FILE = os.path.join(INDICES_DIR, "gallery.npy")

# Ensure directories exist

# Ensure directories exist
def ensure_directories():
    os.makedirs(VIDEO_DIR, exist_ok=True)
    os.makedirs(CROPS_DIR, exist_ok=True)
    os.makedirs(INDICES_DIR, exist_ok=True)

# Run on import to guarantee paths exist
ensure_directories()

if __name__ == "__main__":
    print(f"Configuration loaded. Data directory: {DATA_DIR}")

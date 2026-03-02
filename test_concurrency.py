import sys
import os
import logging
import time

# Add src to path
sys.path.append(os.path.join(os.getcwd(), "vlsse", "src"))
from modules.multi_camera import MultiCameraManager

def test_parallel():
    logging.basicConfig(level=logging.INFO)
    print("--- 🚀 Testing Multi-Camera Parallel Processing ---")
    
    manager = MultiCameraManager(max_workers=2)
    
    # Use existing video files if available, otherwise this will skip
    video_dir = os.path.join("vlsse", "data", "videos")
    files = [os.path.join(video_dir, f) for f in os.listdir(video_dir) if f.endswith(('.mp4', '.avi'))]
    
    if not files:
        print("❌ No videos found in vlsse/data/videos/ to test parallel processing.")
        return

    # Sample up to 2 feeds
    feeds = [{"path": f, "camera_id": f"CAM_TEST_{i}"} for i, f in enumerate(files[:2])]
    
    print(f"Ingesting {len(feeds)} feeds in parallel...")
    start_time = time.time()
    manager.process_feeds(feeds)
    duration = time.time() - start_time
    
    print(f"✅ Parallel ingestion complete in {duration:.2f}s.")

if __name__ == "__main__":
    test_parallel()

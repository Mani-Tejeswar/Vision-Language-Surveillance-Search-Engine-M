import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any
import sys

# Adjust path to access modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from pipeline import Pipeline
import config

class MultiCameraManager:
    """
    Manages multiple vision pipelines running in parallel.
    """
    def __init__(self, max_workers: int = config.MAX_WORKERS):
        self.logger = logging.getLogger(__name__)
        self.max_workers = max_workers
        self.pipelines = [] # Can pool pipelines if needed, but for now we create per task

    def process_feeds(self, feeds: List[Dict[str, str]]):
        """
        Processes multiple video feeds in parallel.
        
        Args:
            feeds: List of dicts with 'path' and 'camera_id'.
        """
        self.logger.info(f"Starting parallel processing for {len(feeds)} feeds with {self.max_workers} workers.")
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = []
            for feed in feeds:
                path = feed.get('path')
                camera_id = feed.get('camera_id', 'Unknown')
                
                if path and os.path.exists(path):
                    # Create a fresh pipeline instance for each thread to avoid state conflicts
                    # if FAISS or other modules have thread-safety concerns
                    pipeline = Pipeline()
                    futures.append(executor.submit(pipeline.process_video, path, camera_id))
                else:
                    self.logger.error(f"Feed path not found: {path}")

            for future in futures:
                try:
                    future.result()
                except Exception as e:
                    self.logger.error(f"Error in pipeline thread: {e}")

if __name__ == "__main__":
    # Test
    logging.basicConfig(level=logging.INFO)
    manager = MultiCameraManager()
    print("MultiCameraManager initialized.")

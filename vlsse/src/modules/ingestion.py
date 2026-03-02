import cv2
import os
import datetime
import logging
from typing import Generator, Tuple, Any

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class VideoProcessor:
    def __init__(self, target_fps: int = 2):
        """
        Initialize VideoProcessor.
        
        Args:
            target_fps (int): Number of frames to extract per second of video.
        """
        self.target_fps = target_fps
        self.logger = logging.getLogger(__name__)

    def process_video(self, video_path: str) -> Generator[Tuple[Any, float, int], None, None]:
        """
        Generator that yields frames from a video file at the specified target FPS.
        
        Args:
            video_path (str): Path to the input video file.
            
        Yields:
            Tuple[numpy.ndarray, float, int]: (Frame image, timestamp in seconds, original frame index)
        """
        if not os.path.exists(video_path):
            self.logger.error(f"Video file not found: {video_path}")
            return

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            self.logger.error(f"Failed to open video: {video_path}")
            return

        original_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / original_fps if original_fps > 0 else 0
        
        self.logger.info(f"Processing video: {video_path}")
        self.logger.info(f"Original FPS: {original_fps:.2f}, Duration: {duration:.2f}s, Total Frames: {total_frames}")

        # Calculate frame interval to achieve target FPS
        # e.g., if Original=30, Target=2, we need to pick every 15th frame.
        if self.target_fps > original_fps:
            self.logger.warning(f"Target FPS ({self.target_fps}) is higher than video FPS ({original_fps}). using original FPS.")
            frame_interval = 1
        else:
            frame_interval = int(round(original_fps / self.target_fps))
        
        if frame_interval < 1:
            frame_interval = 1

        frame_count = 0
        processed_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_interval == 0:
                # Calculate timestamp
                timestamp = frame_count / original_fps
                yield frame, timestamp, frame_count
                processed_count += 1

            frame_count += 1

        cap.release()
        self.logger.info(f"Finished processing. Extracted {processed_count} frames.")

if __name__ == "__main__":
    # Test the processor
    # Create a dummy video or use an existing one if available for testing
    print("This module is designed to be imported. To test, run main.py or provide a video path.")

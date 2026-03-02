import cv2
import os
import torch
from ultralytics import YOLO
from typing import List, Dict, Any
import logging
from datetime import datetime

# Adjust path to access config
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from modules.privacy import apply_face_blur_heuristic

class PersonDetector:
    def __init__(self, model_path: str = config.YOLO_MODEL, conf_threshold: float = config.CONFIDENCE_THRESHOLD):
        self.logger = logging.getLogger(__name__)
        self.conf_threshold = conf_threshold
        try:
            self.model = YOLO(model_path)
            self.logger.info(f"Loaded YOLO model: {model_path}")
        except Exception as e:
            self.logger.error(f"Failed to load YOLO model: {e}")
            raise

    def track(self, frame) -> List[Dict[str, Any]]:
        """
        Detect AND Track persons in a frame using ByteTrack.
        
        Args:
            frame: Numpy array of the image.
            
        Returns:
            List of dictionaries containing bounding boxes, track_ids, and confidence scores.
        """
        # Enable tracking! persist=True is crucial for tracks to persist across frames
        results = self.model.track(frame, classes=[config.CLASS_ID], conf=self.conf_threshold, persist=True, tracker="bytetrack.yaml", verbose=False)
        
        detections = []
        
        for result in results:
            boxes = result.boxes
            # If no detections, boxes is empty
            if boxes.id is None:
                continue
                
            track_ids = boxes.id.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            xyxys = boxes.xyxy.cpu().numpy()
            
            for box, track_id, conf, xyxy in zip(boxes, track_ids, confs, xyxys):
                x1, y1, x2, y2 = xyxy
                
                detections.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": float(conf),
                    "track_id": int(track_id),
                    "class": int(config.CLASS_ID)
                })
        
        return detections

    # Legacy detect method if needed, but track() supersedes it
    def detect(self, frame) -> List[Dict[str, Any]]:
        return self.track(frame)

def save_crop(frame, bbox, output_dir, video_name, frame_idx, detection_idx) -> str:
    """
    Save the cropped person image to disk.
    
    Returns:
        Absolute path to the saved image.
    """
    x1, y1, x2, y2 = bbox
    # Ensure coordinates are within frame bounds
    h, w, _ = frame.shape
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)
    
    if x1 >= x2 or y1 >= y2:
        return None

    # Apply privacy masking
    if config.PRIVACY_MODE:
        crop = apply_face_blur_heuristic(frame, [x1, y1, x2, y2])
    else:
        crop = frame[y1:y2, x1:x2]
    
    # Create a unique filename
    filename = f"{video_name}_frame{frame_idx}_det{detection_idx}.jpg"
    sub_dir = os.path.join(output_dir, video_name)
    os.makedirs(sub_dir, exist_ok=True)
    
    file_path = os.path.join(sub_dir, filename)
    cv2.imwrite(file_path, crop)
    return file_path

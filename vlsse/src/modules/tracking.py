import cv2
import numpy as np
import os
import logging
from collections import defaultdict
from typing import Dict, List, Any, Tuple

# Adjust path to access config
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from modules.detection import save_crop

class TrackManager:
    """
    Manages the state of tracked objects.
    Implements 'Best Shot Selection': Tracks objects over time and decides
    which frames are worth saving for embedding, avoiding redundancy.
    """
    def __init__(self, max_history: int = 30):
        self.logger = logging.getLogger(__name__)
        # Store track history: track_id -> list of (timestamp, bbox, center_point)
        self.tracks = defaultdict(list)
        # Store 'best' shot score for each track to avoid saving blurry/bad frames
        # track_id -> (best_score, best_crop_path)
        self.best_shots = {}
        
        # ACTIVE tracks in the current frame
        self.active_tracks = set()

    def update_tracks(self, detections: List[Dict[str, Any]], frame_idx: int):
        """
        Update track state with new detections from the tracker.
        """
        self.active_tracks = set()
        
        for det in detections:
            track_id = int(det['track_id'])
            self.active_tracks.add(track_id)
            
            bbox = det['bbox']
            conf = det['confidence']
            
            # Simple quality score: confidence * area
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            quality_score = conf * area
            
            det['quality_score'] = quality_score
            
            # Update history
            center_x = (bbox[0] + bbox[2]) / 2
            center_y = (bbox[1] + bbox[3]) / 2
            self.tracks[track_id].append({
                'frame_idx': frame_idx,
                'bbox': bbox,
                'center': (center_x, center_y),
                'score': quality_score
            })

    def should_save_crop(self, track_id: int, quality_score: float) -> bool:
        """
        Decide if we should save this crop.
        Heuristic:
        1. If it's a new track, save.
        2. If the quality is significantly better (> 10%) than previous best, save.
        3. If it's been X seconds since last save (to capture appearance changes), save.
        """
        if track_id not in self.best_shots:
            return True
            
        current_best_score, _ = self.best_shots[track_id]
        
        # Improvement heuristic
        if quality_score > current_best_score * 1.1:
            return True
            
        # Time-based heuristic could be added here (e.g., save every 5 seconds)
        # For now, let's stick to quality improvement to save space
        return False

    def register_save(self, track_id: int, quality_score: float, path: str):
        """Update the best shot record."""
        current_best = self.best_shots.get(track_id, (0, ""))
        if quality_score > current_best[0]:
            self.best_shots[track_id] = (quality_score, path)
            
    def get_track_history(self, track_id: int) -> List[Dict]:
        return self.tracks.get(track_id, [])


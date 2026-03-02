import os
import logging
import numpy as np
from tqdm import tqdm
from datetime import datetime
from collections import defaultdict
from typing import List, Dict, Any

from modules.ingestion import VideoProcessor
from modules.detection import PersonDetector, save_crop
from modules.embedding import Embedder
from modules.indexing import VectorIndex
from modules.tracking import TrackManager
from modules.reid import GlobalReID
from modules.behavior import BehaviorAnalyzer
from modules.governance import GovernanceEngine
from modules.alerts import AlertManager
import config

class Pipeline:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.processor = VideoProcessor(target_fps=30) # High FPS for tracking
        self.detector = PersonDetector()
        self.tracker = TrackManager()
        self.embedder = Embedder()
        self.reid = GlobalReID(match_threshold=config.REID_THRESHOLD)
        self.behavior_analyzer = BehaviorAnalyzer()
        self.governance = GovernanceEngine()
        self.alert_manager = AlertManager()
        self.index = VectorIndex()
        self.index.load()

    def process_video(self, video_path: str, camera_id: str = "CAM_01"):
        if not os.path.exists(video_path):
            self.logger.error(f"Video not found: {video_path}")
            return

        video_name = os.path.splitext(os.path.basename(video_path))[0]
        self.logger.info(f"Starting pipeline for video: {video_name} (Camera: {camera_id})")
        
        self.governance.log_event("INGEST_START", {"video": video_name, "path": video_path, "camera": camera_id})

        track_to_global = {}
        next_global_id = self.reid._get_next_global_id(self.index)
        track_frames = defaultdict(list)
        
        frames_gen = self.processor.process_video(video_path)
        
        # Buffer for batch processing
        batch_crops = []
        batch_meta = []
        batch_size = 16 # Optimized for GPU memory

        for frame, timestamp, frame_idx in tqdm(frames_gen, desc=f"Processing {video_name}"):
            detections = self.detector.track(frame)
            self.tracker.update_tracks(detections, frame_idx)
            
            for det in detections:
                track_id = det['track_id']
                quality = det['quality_score'] if 'quality_score' in det else det['confidence']
                bbox = det['bbox']
                
                if self.tracker.should_save_crop(track_id, quality):
                    crop_path = save_crop(frame, bbox, config.CROPS_DIR, video_name, frame_idx, track_id)
                    
                    if crop_path:
                        self.tracker.register_save(track_id, quality, crop_path)
                        track_frames[track_id].append(crop_path)
                        
                        meta = {
                            "video_name": video_name,
                            "timestamp": timestamp,
                            "ingest_time": datetime.now().isoformat(),
                            "frame_idx": frame_idx,
                            "camera_id": camera_id,
                            "crop_path": crop_path,
                            "bbox": bbox,
                            "confidence": det['confidence'],
                            "track_id": track_id,
                        }
                        
                        batch_crops.append(crop_path)
                        batch_meta.append(meta)

            if len(batch_crops) >= batch_size:
                self._flush_batch(batch_crops, batch_meta, track_to_global, next_global_id)
                next_global_id = self.reid._get_next_global_id(self.index)
                batch_crops = []
                batch_meta = []

        # Final flush
        if batch_crops:
            self._flush_batch(batch_crops, batch_meta, track_to_global, next_global_id)

        # Behavioral Analysis
        if config.ENABLE_BEHAVIOR_ANALYSIS:
            self._analyze_behavior(video_name, track_frames)

        self.index.save()
        self.reid.save_gallery()
        self.logger.info(f"Pipeline complete for {video_name}.")

    def _flush_batch(self, crops, metas, track_to_global, next_id):
        embeddings = self.embedder.get_batch_embeddings(crops)
        
        for i, (embedding, meta) in enumerate(zip(embeddings, metas)):
            track_id = meta['track_id']
            
            if track_id not in track_to_global:
                g_id = self.reid.find_global_match(embedding, self.index)
                if g_id == -1:
                    g_id = self.reid._get_next_global_id(self.index)
                track_to_global[track_id] = g_id
            
            meta['global_id'] = track_to_global[track_id]
            # Update Identity Hub
            self.reid.update_identity_hub(meta['global_id'], embedding)
        
        self.index.add_vectors(embeddings, metas)

    def _analyze_behavior(self, video_name, track_frames):
        self.logger.info("Starting temporal behavior analysis...")
        for track_id, frames in tqdm(track_frames.items(), desc="Behavioral Tagging"):
            if len(frames) >= config.BEHAVIOR_MIN_FRAMES:
                tags = self.behavior_analyzer.extract_action_tags(frames)
                if tags:
                    # Check for suspicious behaviors
                    suspicious_matches = [t for t in tags if any(s.lower() in t.lower() for s in config.SUSPICIOUS_TAGS)]
                    if suspicious_matches:
                        subject = f"Suspicious Activity Detected (Track #{track_id})"
                        message = (f"Suspicious behavior(s) '{', '.join(suspicious_matches)}' "
                                   f"detected in track #{track_id} from video '{video_name}'.\n"
                                   f"Total tags: {', '.join(tags)}")
                        # Use the last frame of the track as evidence
                        evidence_path = frames[-1] if frames else None
                        self.alert_manager.send_alert(subject, message, evidence_path)

                    for meta in self.index.metadata:
                        if meta.get('video_name') == video_name and meta.get('track_id') == track_id:
                            meta['behavior_tags'] = tags

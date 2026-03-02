import numpy as np
import logging
import os
import sys
from typing import List, Dict, Any, Tuple

# Adjust path to access config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class GlobalReID:
    """
    Manages Global Identities. 
    Matches local track embeddings against a global gallery to cluster 
    the same individual across different videos/cameras.
    """
    def __init__(self, match_threshold: float = 0.85):
        self.logger = logging.getLogger(__name__)
        self.match_threshold = match_threshold
        # gallery: global_id -> list of representative embeddings (np.ndarray)
        self.gallery = {} 
        self.load_gallery()

    def load_gallery(self):
        """Load gallery from disk if it exists."""
        if os.path.exists(config.GALLERY_FILE):
            try:
                data = np.load(config.GALLERY_FILE, allow_pickle=True).item()
                self.gallery = data
                self.logger.info(f"Loaded Identity Hub gallery with {len(self.gallery)} identities.")
            except Exception as e:
                self.logger.error(f"Failed to load gallery: {e}")

    def save_gallery(self):
        """Save gallery to disk."""
        try:
            np.save(config.GALLERY_FILE, self.gallery)
            self.logger.info(f"Saved Identity Hub gallery to {config.GALLERY_FILE}")
        except Exception as e:
            self.logger.error(f"Failed to save gallery: {e}")

    def find_global_match(self, embedding: np.ndarray, index) -> int:
        """
        Check if an embedding matches an existing identity using the Hub first, 
        then falling back to the global index.
        """
        # 1. Check the local gallery (Identity Hub) for high similarity
        best_score = -1
        best_gid = -1
        
        for gid, reps in self.gallery.items():
            for rep in reps:
                # Cosine similarity since embeddings are normalized
                score = np.dot(embedding, rep)
                if score > best_score:
                    best_score = score
                    best_gid = gid
        
        if best_score > self.match_threshold:
            self.logger.info(f"Identity Hub Match: Global ID {best_gid} (Score: {best_score:.3f})")
            return best_gid
            
        # 2. Fallback to FAISS index search
        if index is None or index.index.ntotal == 0:
            return -1
            
        results = index.search(embedding, k=1)
        if not results:
            return -1
            
        match_meta, score = results[0]
        if score > self.match_threshold:
            gid = match_meta.get('global_id', -1)
            # Add to local gallery for faster future lookup
            if gid != -1:
                self.update_identity_hub(gid, embedding)
            return gid
            
        return -1

    def merge_identities(self, source_gid: int, target_gid: int, index_metadata: List[Dict]) -> List[Dict]:
        """
        Merge all entries from source_gid into target_gid.
        """
        self.logger.info(f"Merging Identity #{source_gid} into #{target_gid}")
        
        # Merge galleries
        if source_gid in self.gallery:
            target_reps = self.gallery.get(target_gid, [])
            source_reps = self.gallery[source_gid]
            # Keep unique/diverse reps
            for s_rep in source_reps:
                if len(target_reps) < 5:
                    target_reps.append(s_rep)
            self.gallery[target_gid] = target_reps
            del self.gallery[source_gid]
            
        # Update metadata records
        updated_count = 0
        for meta in index_metadata:
            if meta.get('global_id') == source_gid:
                meta['global_id'] = target_gid
                updated_count += 1
                
        self.logger.info(f"Updated {updated_count} metadata records.")
        return index_metadata

    def update_identity_hub(self, global_id: int, embedding: np.ndarray):
        """
        Update the gallery with a new representative embedding for an identity.
        This allows matching against different angles/lightings.
        """
        if global_id not in self.gallery:
            self.gallery[global_id] = []
        
        # Simple policy: keep up to 5 diverse embeddings
        if len(self.gallery[global_id]) < 5:
            self.gallery[global_id].append(embedding)
        else:
            # Replace oldest or least similar? (Simplification: replace randomly)
            idx = np.random.randint(0, 5)
            self.gallery[global_id][idx] = embedding

    def _get_next_global_id(self, index) -> int:
        if not index or not index.metadata:
            return 1
        ids = [m.get('global_id', 0) for m in index.metadata]
        return max(ids) + 1 if ids else 1

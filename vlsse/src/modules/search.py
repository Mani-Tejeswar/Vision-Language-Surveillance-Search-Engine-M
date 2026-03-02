import logging
import numpy as np
from typing import List, Dict, Any, Tuple
import os
import sys

# Adjust path to access config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from modules.embedding import Embedder
from modules.indexing import VectorIndex

class SearchEngine:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.embedder = Embedder()
        self.index = VectorIndex()
        self.index.load()

    def search(self, query_text: str, k: int = 10, filters: Dict[str, Any] = None) -> List[Tuple[Dict[str, Any], float]]:
        """
        Search for surveillance footage using text query with optional filters.
        """
        self.logger.info(f"Searching for: '{query_text}' with filters: {filters}")
        
        # 1. Generate text embedding
        query_vector = self.embedder.get_text_embedding(query_text)
        
        # 2. Search in FAISS index (Get more results initially to allow for filtering)
        search_k = k * 5 if filters else k * 2
        visual_results = self.index.search(query_vector, k=search_k)
        
        # 3. Apply Filters
        filtered_results = []
        for meta, score in visual_results:
            if filters:
                # Camera Filter
                if filters.get('camera_id') and meta.get('camera_id') != filters['camera_id']:
                    continue
                # Confidence Filter
                if filters.get('min_confidence') and meta.get('confidence', 0) < filters['min_confidence']:
                    continue
                # Time Range Filter (Assumes ingest_time is ISO format)
                if filters.get('start_time'):
                    ingest_time = datetime.fromisoformat(meta.get('ingest_time'))
                    if ingest_time < filters['start_time']:
                        continue
            
            filtered_results.append((meta, score))

        # 4. Behavioral Analysis Search
        query_keywords = set(query_text.lower().split())
        
        # Merge behavior matches
        combined = {}
        for meta, score in filtered_results:
            path = meta['crop_path']
            tags = meta.get('behavior_tags', [])
            
            # Boost score if keyword matched in tags
            boost = 0.5 if any(kw in " ".join(tags).lower() for kw in query_keywords) else 0.0
            combined[path] = (meta, score + boost)

        # Sort and return
        sorted_results = sorted(combined.values(), key=lambda x: x[1], reverse=True)
        return sorted_results[:k]

    def search_by_image(self, image_input, k: int = 10) -> List[Tuple[Dict[str, Any], float]]:
        """
        Search for surveillance footage using an image query (Visual Search).
        
        Args:
            image_input: Path to image, PIL Image, or numpy array.
            k (int): Number of results to return.
        """
        self.logger.info(f"Searching by image query...")
        
        # 1. Generate image embedding
        query_vector = self.embedder.get_image_embedding(image_input)
        
        # 2. Search in FAISS index
        results = self.index.search(query_vector, k=k)
        
        return results

if __name__ == "__main__":
    # Test
    engine = SearchEngine()
    # Assuming index is built
    # results = engine.search("person in red")
    # print(results)

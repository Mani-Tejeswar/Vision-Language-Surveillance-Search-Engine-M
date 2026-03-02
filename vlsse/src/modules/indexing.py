import faiss
import numpy as np
import json
import os
import logging
from typing import List, Dict, Any, Tuple

# Adjust path to access config
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class VectorIndex:
    def __init__(self, index_file: str = config.INDEX_FILE, metadata_file: str = config.METADATA_FILE):
        self.logger = logging.getLogger(__name__)
        self.index_file = index_file
        self.metadata_file = metadata_file
        self.dim = config.EMBEDDING_DIM
        self.index = None
        self.metadata = []

    def create_index(self):
        """Create a new FAISS index."""
        self.index = faiss.IndexFlatIP(self.dim)
        self.logger.info(f"Created new FAISS index with dimension {self.dim}")

    def add_vectors(self, vectors: np.ndarray, metadata: List[Dict[str, Any]]):
        """
        Add vectors and corresponding metadata to the index.
        
        Args:
            vectors: Numpy array of shape (N, dim).
            metadata: List of N dictionaries.
        """
        if self.index is None:
            self.create_index()
            
        if vectors.shape[1] != self.dim:
            raise ValueError(f"Vector dimension mismatch. Expected {self.dim}, got {vectors.shape[1]}")
            
        self.index.add(vectors.astype('float32'))
        self.metadata.extend(metadata)
        self.logger.info(f"Added {len(vectors)} vectors to index.")

    def save(self):
        """Save the index and metadata to disk."""
        if self.index is None:
            self.logger.warning("No index to save.")
            return

        faiss.write_index(self.index, self.index_file)
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=4)
        self.logger.info(f"Saved index to {self.index_file} and metadata to {self.metadata_file}")

    def load(self):
        """Load the index and metadata from disk."""
        if not os.path.exists(self.index_file) or not os.path.exists(self.metadata_file):
            self.logger.warning("Index or metadata file not found. Starting with empty index.")
            self.create_index()
            return

        self.index = faiss.read_index(self.index_file)
        with open(self.metadata_file, 'r') as f:
            self.metadata = json.load(f)
        self.logger.info(f"Loaded index with {self.index.ntotal} vectors.")

    def search(self, query_vector: np.ndarray, k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """
        Search the index for the nearest neighbors.
        
        Args:
            query_vector: Numpy array of shape (dim,).
            k: Number of results to return.
            
        Returns:
            List of tuples (metadata, score).
        """
        if self.index is None or self.index.ntotal == 0:
            self.logger.warning("Index is empty.")
            return []

        # Ensure query is 2D array (1, dim)
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
            
        distances, indices = self.index.search(query_vector.astype('float32'), k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1 and idx < len(self.metadata):
                results.append((self.metadata[idx], float(distances[0][i])))
                
        return results

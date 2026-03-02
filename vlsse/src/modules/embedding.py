import torch
from typing import List, Any, Dict
import clip
from PIL import Image
import numpy as np
import logging
import os
import sys

# Adjust path to access config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class Embedder:
    def __init__(self, model_name: str = config.CLIP_MODEL_NAME):
        self.logger = logging.getLogger(__name__)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.logger.info(f"Using device: {self.device} for CLIP embeddings.")
        
        try:
            # Note: config.CLIP_MODEL_NAME is "openai/clip-vit-base-patch32", 
            # but for the `clip` library we usually pass "ViT-B/32".
            # Let's mapping or just hardcode for simplicity if we use the official clip repo.
            # Ideally we should use the model name from config but map it to what clip.load expects
            model_map = {
                "openai/clip-vit-base-patch32": "ViT-B/32",
                "openai/clip-vit-large-patch14": "ViT-L/14"
            }
            clip_model_name = model_map.get(model_name, "ViT-B/32")
            
            self.model, self.preprocess = clip.load(clip_model_name, device=self.device)
            self.logger.info(f"Loaded CLIP model: {clip_model_name}")
        except Exception as e:
            self.logger.error(f"Failed to load CLIP model: {e}")
            raise

    def get_batch_embeddings(self, images: List[Any]) -> np.ndarray:
        """
        Generate embeddings for a batch of images.
        """
        if not images:
            return np.array([])
            
        processed_images = []
        for img_input in images:
            try:
                if isinstance(img_input, str):
                    image = Image.open(img_input)
                elif isinstance(img_input, np.ndarray):
                    image = Image.fromarray(img_input[:, :, ::-1])
                else:
                    image = img_input
                processed_images.append(self.preprocess(image))
            except Exception as e:
                self.logger.error(f"Error processing image in batch: {e}")
                # Append a dummy image to keep batch size consistent if needed, 
                # but better to handle errors per item if possible.
        
        if not processed_images:
            return np.zeros((0, config.EMBEDDING_DIM))

        image_tensors = torch.stack(processed_images).to(self.device)
        
        with torch.no_grad():
            image_features = self.model.encode_image(image_tensors)
            
        # Normalize
        image_features /= image_features.norm(dim=-1, keepdim=True)
        return image_features.cpu().numpy()

    def get_image_embedding(self, image_input) -> np.ndarray:
        """
        Generate embedding for an image.
        """
        embeddings = self.get_batch_embeddings([image_input])
        if embeddings.shape[0] > 0:
            return embeddings[0]
        return np.zeros(config.EMBEDDING_DIM)

    def get_text_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for a text query.
        
        Args:
            text (str): The search query.
            
        Returns:
            Numpy array of shape (512,) representing the embedding.
        """
        try:
            text_tokens = clip.tokenize([text]).to(self.device)
            
            with torch.no_grad():
                text_features = self.model.encode_text(text_tokens)
                
            # Normalize
            text_features /= text_features.norm(dim=-1, keepdim=True)
            return text_features.cpu().numpy().flatten()
            
        except Exception as e:
            self.logger.error(f"Error generating text embedding: {e}")
            return np.zeros(config.EMBEDDING_DIM)

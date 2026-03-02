from google import genai
import os
import sys
import logging
from PIL import Image
from typing import List, Dict, Any

# Adjust path to access config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class VLMReasoning:
    def __init__(self, api_key: str = None):
        self.logger = logging.getLogger(__name__)
        
        # Use provided key or fallback to config
        self.api_key = api_key if api_key else config.GEMINI_API_KEY
        
        if not self.api_key:
            self.logger.warning("Gemini API Key not found. VLM features will be disabled.")
            self.client = None
            return

        try:
            self.client = genai.Client(api_key=self.api_key)
            self.logger.info(f"Initialized Gemini Client for model: {config.GEMINI_MODEL_NAME}")
        except Exception as e:
            self.logger.error(f"Failed to initialize Gemini Client: {e}")
            self.client = None

    def generate_profile(self, image_path: str) -> str:
        """
        Generate a forensic profile of the person in the image.
        """
        if not self.client:
            return "Error: Gemini API Key not configured."

        if not os.path.exists(image_path):
            return f"Error: Image not found at {image_path}"

        try:
            image = Image.open(image_path)
            
            prompt = """
            Analyze this image for a surveillance forensic report. 
            Describe the person's appearance in detail, covering:
            1. Estimated Age & Gender
            2. Clothing (Upper body, Lower body, Footwear - colors and types)
            3. Accessories (Backpacks, Hats, Glasses, etc.)
            4. Distinctive Features (Hair style/color, logos on clothes)
            
            Format the output as a concise bulleted list.
            """
            
            response = self.client.models.generate_content(
                model=config.GEMINI_MODEL_NAME,
                contents=[prompt, image]
            )
            return response.text
            
        except Exception as e:
            self.logger.error(f"VLM Generation Error: {e}")
            return f"Error generating profile: {str(e)}"

    def generate_storyline(self, image_paths: List[str]) -> str:
        """
        Generate a narrative 'storyline' based on a sequence of images from a track.
        """
        if not self.client:
            return "Error: Gemini API Key not configured."

        valid_images = []
        for path in image_paths:
            if os.path.exists(path):
                try:
                    valid_images.append(Image.open(path))
                except Exception as e:
                    self.logger.warning(f"Failed to open image {path}: {e}")

        if not valid_images:
            return "Error: No valid images found for storyline generation."

        try:
            prompt = """
            Analyze this sequence of images from a surveillance track.
            Construct a concise narrative of the person's actions and state. 
            Mention:
            1. Their appearance, initial entry, and direction of travel.
            2. Any notable actions or micro-interactions (e.g., checking phone, carrying objects, looking over shoulder).
            3. Their facial expressions and emotional state if visible (e.g., smiling, focused, hurried, angry).
            
            Keep the tone professional and forensic. Max 120 words.
            """
            
            # Send all images in the sequence to the model
            contents = [prompt] + valid_images
            
            response = self.client.models.generate_content(
                model=config.GEMINI_MODEL_NAME,
                contents=contents
            )
            return response.text
            
        except Exception as e:
            self.logger.error(f"VLM Storyline Generation Error: {e}")
            return f"Error generating storyline: {str(e)}"
            
    def generate_comprehensive_report(self, identity_id: int, metadata: List[Dict], image_paths: List[str]) -> str:
        """
        Generate a detailed forensic report for an identity.
        """
        if not self.client:
            return "Error: Gemini API Key not configured."

        valid_images = []
        for path in image_paths[:5]: # Sample for report
            if os.path.exists(path):
                try:
                    valid_images.append(Image.open(path))
                except: pass

        if not valid_images:
            return "Error: No valid images for report."

        try:
            # Prepare metadata context
            cameras = set(m.get('camera_id') for m in metadata)
            start_time = min(m.get('timestamp', 0) for m in metadata)
            end_time = max(m.get('timestamp', 0) for m in metadata)
            total_events = len(metadata)
            
            prompt = f"""
            Generate a formal Forensic Intelligence Report for Subject #{identity_id}.
            
            Data Summary:
            - Capture Period: {start_time:.2f}s to {end_time:.2f}s
            - Sources: {', '.join(cameras)}
            - Observation Points: {total_events}
            
            Based on the provided images, please:
            1. Provide a physical description (Appearance, clothing).
            2. Detail chronological behavioral patterns and facial expressions.
            3. Assess overall 'state' (hurried, calm, suspicious, interacting with phone/objects).
            4. Provide a summarized narrative of their actions across the video.
            
            Format as a clear, professional memorandum.
            """
            
            contents = [prompt] + valid_images
            
            response = self.client.models.generate_content(
                model=config.GEMINI_MODEL_NAME,
                contents=contents
            )
            return response.text
            
        except Exception as e:
            self.logger.error(f"VLM Report Error: {e}")
            return f"Error generating report: {str(e)}"

if __name__ == "__main__":
    # Test
    vlm = VLMReasoning()
    print("VLM Initialized:", vlm.client is not None)

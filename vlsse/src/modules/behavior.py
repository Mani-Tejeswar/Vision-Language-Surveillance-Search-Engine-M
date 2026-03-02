import os
import logging
from typing import List, Dict, Any
from PIL import Image
import sys

# Adjust path to access config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from modules.vlm import VLMReasoning

class BehaviorAnalyzer(VLMReasoning):
    """
    Extends VLMReasoning to specifically handle temporal action tagging.
    """
    def __init__(self, api_key: str = None):
        super().__init__(api_key)

    def extract_action_tags(self, image_paths: List[str]) -> List[str]:
        """
        Analyze a sequence of track frames and return behavioral tags.
        """
        if not self.client:
            return []

        valid_images = []
        for path in image_paths:
            if os.path.exists(path):
                try:
                    valid_images.append(Image.open(path))
                except Exception as e:
                    self.logger.warning(f"Failed to open image {path}: {e}")

        if not valid_images:
            return []

        # Sampling key frames to stay within token/complexity limits (e.g. max 5 frames)
        if len(valid_images) > 6:
            step = len(valid_images) // 5
            valid_images = valid_images[::step][:5]

        try:
            prompt = """
            Analyze this sequence of surveillance images showing a single person.
            Identify the primary actions, behaviors, and facial expressions.
            Return ONLY a comma-separated list of short action/state tags.
            Example: running, smiling, checking phone, carrying heavy bag, loitering, looking hurried
            If no specific action is clear, return 'walking'.
            """
            
            contents = [prompt] + valid_images
            
            response = self.client.models.generate_content(
                model=config.GEMINI_MODEL_NAME,
                contents=contents
            )
            
            # Parse comma separated tags
            tags_str = response.text.lower().strip()
            tags = [t.strip() for t in tags_str.split(',') if t.strip()]
            
            self.logger.info(f"Extracted behavior tags: {tags}")
            return tags
            
        except Exception as e:
            self.logger.error(f"Behavior Extraction Error: {e}")
            return []
    @staticmethod
    def flag_specific_behaviors(tags: List[str]) -> List[str]:
        """
        Scan tags for specific user-requested behaviors (phone use, talking).
        """
        flags = []
        target_behaviors = {
            "phone": ["phone", "cellphone", "mobile", "calling"],
            "talking": ["talking", "conversing", "chatting", "speaking"]
        }
        
        for flag_type, keywords in target_behaviors.items():
            if any(kw in " ".join(tags).lower() for kw in keywords):
                flags.append(flag_type.upper())
        return flags

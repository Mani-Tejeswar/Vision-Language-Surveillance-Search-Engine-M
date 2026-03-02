import cv2
import numpy as np
import os
import sys

# Adjust path to access config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def apply_privacy_mask(frame, bbox, blur_factor=config.BLUR_FACTOR):
    """
    Applies a Gaussian blur to the region defined by bbox in the frame.
    In a person detection context, we often blur the head (top 20-30% of bbox)
    or the entire person depending on the policy. 
    Here, we'll implement a 'Head Blur' heuristic and 'Full Body blur' option.
    """
    if not config.PRIVACY_MODE:
        return frame

    x1, y1, x2, y2 = bbox
    h, w, _ = frame.shape
    
    # Clip coordinates
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    
    if x1 >= x2 or y1 >= y2:
        return frame

    # Extract the region
    roi = frame[y1:y2, x1:x2]
    
    # Ensure kernel size is odd
    kernel_size = (blur_factor * 2 + 1, blur_factor * 2 + 1)
    
    # Option A: Full Body Blur
    blurred_roi = cv2.GaussianBlur(roi, kernel_size, 0)
    
    # Replace in original frame or return the blurred crop?
    # Usually, we want to replace it in the frame if we are showing the whole frame,
    # but for VLSSE, we save crops. So we can just return a blurred crop.
    
    return blurred_roi

def apply_face_blur_heuristic(frame, bbox, blur_factor=config.BLUR_FACTOR):
    """
    Blur only the top 30% of the bounding box (where the face usually is).
    """
    if not config.PRIVACY_MODE:
        return frame[bbox[1]:bbox[3], bbox[0]:bbox[2]]

    x1, y1, x2, y2 = bbox
    h, w, _ = frame.shape
    
    # Clip
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    
    crop = frame[y1:y2, x1:x2].copy()
    crop_h, crop_w, _ = crop.shape
    
    if crop_h == 0 or crop_w == 0:
        return crop

    # Face region heuristic: Top 33% of the box
    face_h = int(crop_h * 0.33)
    face_roi = crop[0:face_h, 0:crop_w]
    
    kernel_size = (blur_factor * 2 + 1, blur_factor * 2 + 1)
    blurred_face = cv2.GaussianBlur(face_roi, kernel_size, 0)
    
    crop[0:face_h, 0:crop_w] = blurred_face
    
    return crop

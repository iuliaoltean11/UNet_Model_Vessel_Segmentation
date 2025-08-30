import os
import random
import numpy as np
import torch
import cv2

def seeding(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def epoch_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs

def postprocess_mask(mask):
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.erode(mask, kernel, iterations=1)
    return mask

def overlay_vessels(image, mask, alpha=0.5):
    # Ensure image is in BGR and mask is binary
    image = image.astype(np.uint8)
    mask = (mask > 0.5).astype(np.uint8) * 255

    # Create a blue overlay for the vessels
    overlay = np.zeros_like(image)
    overlay[mask > 0] = [255, 0, 0]  # Blue in BGR

    # Blend the overlay with the original image
    result = cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0.0)
    return result

def generate_confidence_map(prob_map):
    prob_map = prob_map.squeeze()
    confidence_map = np.zeros((prob_map.shape[0], prob_map.shape[1], 3), dtype=np.uint8)
    confidence_map[prob_map > 0.9] = [0, 255, 0]  # Verde (RGB)
    confidence_map[(prob_map >= 0.5) & (prob_map <= 0.9)] = [255, 165, 0]  # Portocaliu aprins (RGB)
    confidence_map[prob_map < 0.5] = [255, 0, 0]  # Roșu (RGB)
    confidence_map = cv2.cvtColor(confidence_map, cv2.COLOR_RGB2BGR)
    return confidence_map
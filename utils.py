import numpy as np
import cv2
from config import *

def extract_color_histogram(image, bbox):
    import cv2
    x1, y1, x2, y2 = bbox
    h, w = image.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    
    patch = image[y1:y2, x1:x2]
    if patch.size == 0:
        return np.zeros(51, dtype=np.float32)
    
    patch = cv2.resize(patch, (32, 32))
    hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    
    h_hist = cv2.calcHist([hsv_patch], [0], None, [16], [0, 180])
    s_hist = cv2.calcHist([hsv_patch], [1], None, [12], [0, 256])
    v_hist = cv2.calcHist([hsv_patch], [2], None, [8], [0, 256])
    
    flat_hist = cv2.calcHist([hsv_patch], [0, 1, 2], None, [4, 4, 4], [0, 180, 0, 256, 0, 256])
    
    combined = np.concatenate([h_hist.flatten(), s_hist.flatten(), v_hist.flatten(), flat_hist.flatten()])
    norm = np.linalg.norm(combined) + 1e-6
    return combined / norm

def extract_jersey_features(image, bbox):
    import cv2
    x1, y1, x2, y2 = bbox
    h_total = y2 - y1
    
    t1 = y1 + int(h_total * 0.2)
    t2 = y1 + int(h_total * 0.7)
    
    im_h, im_w = image.shape[:2]
    t1, t2 = max(0, t1), min(im_h, t2)
    x1, x2 = max(0, x1), min(im_w, x2)
    
    torso_patch = image[t1:t2, x1:x2]
    if torso_patch.size == 0:
        return np.zeros(24, dtype=np.float32), np.zeros(8, dtype=np.float32)
    
    torso_patch = cv2.resize(torso_patch, (32, 32))
    
    hsv_torso = cv2.cvtColor(torso_patch, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv_torso], [0], None, [16], [0, 180])
    s_hist = cv2.calcHist([hsv_torso], [1], None, [8], [0, 256])
    v_hist = cv2.calcHist([hsv_torso], [2], None, [8], [0, 256])
    j_hist = np.concatenate([h_hist.flatten(), s_hist.flatten(), v_hist.flatten()])
    j_hist /= (np.linalg.norm(j_hist) + 1e-6)
    
    gray_torso = cv2.cvtColor(torso_patch, cv2.COLOR_BGR2GRAY)
    lbp = np.zeros_like(gray_torso, dtype=np.int32)
    for i in range(8):
        theta = i * np.pi / 4
        dx, dy = int(round(np.cos(theta))), int(round(np.sin(theta)))
        shifted = np.roll(np.roll(gray_torso, dx, axis=1), dy, axis=0)
        lbp += (shifted > gray_torso).astype(np.int32) * (2**i)
    
    j_pattern = cv2.calcHist([lbp.astype(np.uint8)], [0], None, [16], [0, 256]).flatten()
    j_pattern /= (np.linalg.norm(j_pattern) + 1e-6)
    
    return j_hist, j_pattern

def fast_cosine_similarity(u, v):
    dot = np.dot(u, v)
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    return dot / norm if norm > 0 else 0

def calculate_similarity(track, color_hist, jersey_hist, jersey_pattern, bbox, width, height):
    color_sim = fast_cosine_similarity(track.color_hist, color_hist)
    
    track_jersey_color = track.color_hist[:32]
    if track_jersey_color.shape == jersey_hist.shape:
        jersey_sim = fast_cosine_similarity(track_jersey_color, jersey_hist)
    else:
        jersey_sim = 0
        
    if hasattr(track, 'jersey_signature') and track.jersey_signature is not None:
        if track.jersey_signature.shape == jersey_pattern.shape:
            pattern_sim = fast_cosine_similarity(track.jersey_signature, jersey_pattern)
        else:
            pattern_sim = 0
    else:
        pattern_sim = 0
        
    spatial_sim = calculate_spatial_consistency(track, bbox, width, height)
    
    total_sim = (COLOR_WEIGHT * max(0, color_sim) + 
                 JERSEY_WEIGHT * max(0, jersey_sim) + 
                 PATTERN_WEIGHT * max(0, pattern_sim) +
                 SPATIAL_WEIGHT * spatial_sim)
    
    return total_sim

def calculate_spatial_consistency(track, bbox, width, height):
    if not track.exit_position:
        return 0.0
    x1, y1, x2, y2 = bbox
    if track.exit_position == 'left' and x1 <= EDGE_THRESHOLD:
        return 1.0
    if track.exit_position == 'right' and x2 >= width - EDGE_THRESHOLD:
        return 1.0
    if track.exit_position == 'top' and y1 <= EDGE_THRESHOLD:
        return 1.0
    if track.exit_position == 'bottom' and y2 >= height - EDGE_THRESHOLD:
        return 1.0
    return 0.0

def get_exit_position(bbox, width, height):
    x1, y1, x2, y2 = bbox
    if x1 <= EDGE_THRESHOLD:
        return 'left'
    elif x2 >= width - EDGE_THRESHOLD:
        return 'right'
    elif y1 <= EDGE_THRESHOLD:
        return 'top'
    elif y2 >= height - EDGE_THRESHOLD:
        return 'bottom'
    return None

def calculate_iou(box1, box2):
    x1, y1, x2, y2 = box1
    x3, y3, x4, y4 = box2
    xi1, yi1 = max(x1, x3), max(y1, y3)
    xi2, yi2 = min(x2, x4), min(y2, y4)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    area1 = (x2 - x1) * (y2 - y1)
    area2 = (x4 - x3) * (y4 - y3)
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0

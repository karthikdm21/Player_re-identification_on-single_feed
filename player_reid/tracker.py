from scipy.optimize import linear_sum_assignment
import numpy as np

from .config import REID_THRESHOLD
from .features import (calculate_iou, calculate_similarity, extract_color_histogram,
                       extract_jersey_features, get_exit_position)
from .track import Track


def assignments(scores, minimum):
    """Prefer more valid matches, then a larger total score among those matches."""
    if not scores.size:
        return []
    valid = scores >= minimum
    bonus = min(scores.shape) + 1
    rows, cols = linear_sum_assignment(np.where(valid, -(bonus + scores), 0.0))
    return [(int(i), int(j)) for i, j in zip(rows, cols) if valid[i, j]]


class PlayerTracker:
    def __init__(self, max_gap=30, min_hits=3):
        self.max_gap = max_gap
        self.min_hits = min_hits
        self.tracks = {}
        self.next_id = 0
        self.last_detection_frame = None

    def update(self, frame_number, image, boxes):
        height, width = image.shape[:2]
        for tid in list(self.tracks):
            if frame_number - self.tracks[tid].last_seen > self.max_gap:
                del self.tracks[tid]

        # First match players seen at the preceding detector call by overlap.
        recent = [t for t in self.tracks.values()
                  if t.last_seen == self.last_detection_frame]
        ious = np.zeros((len(recent), len(boxes)))
        for i, track in enumerate(recent):
            for j, bbox in enumerate(boxes):
                ious[i, j] = calculate_iou(track.predict(frame_number), bbox)

        used_boxes, used_ids = set(), set()
        for i, j in assignments(ious, 0.4):
            track = recent[i]
            track.observe(boxes[j], frame_number)
            used_boxes.add(j)
            used_ids.add(track.id)

        # Compare only unmatched detections against the player's stored features.
        candidates = [t for t in self.tracks.values() if t.id not in used_ids]
        remaining = [j for j in range(len(boxes)) if j not in used_boxes]
        features = {}
        for j in remaining:
            bbox = boxes[j]
            features[j] = (extract_color_histogram(image, bbox),
                           *extract_jersey_features(image, bbox))

        scores = np.zeros((len(candidates), len(remaining)))
        for i, track in enumerate(candidates):
            for k, j in enumerate(remaining):
                scores[i, k] = calculate_similarity(
                    track, *features[j], boxes[j], width, height)

        for i, k in assignments(scores, REID_THRESHOLD):
            j = remaining[k]
            track = candidates[i]
            track.observe(boxes[j], frame_number)
            track.color_hist, track.jersey_hist, track.jersey_signature = features[j]
            used_boxes.add(j)

        for j in remaining:
            if j not in used_boxes:
                tid = self.next_id
                self.tracks[tid] = Track(tid, boxes[j], *features[j], frame_number)
                self.next_id += 1

        for track in self.tracks.values():
            if track.last_seen < frame_number and track.exit_position is None:
                track.exit_position = get_exit_position(track.bbox, width, height)
        self.last_detection_frame = frame_number

    def visible(self, frame_number):
        # Predict only between detector calls; a missed detection is not a sighting.
        return {t.id: t.predict(frame_number) for t in self.tracks.values()
                if t.hits >= self.min_hits and t.last_seen == self.last_detection_frame
                and frame_number - t.last_seen <= self.max_gap}

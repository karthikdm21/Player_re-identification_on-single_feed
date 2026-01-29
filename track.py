from dataclasses import dataclass, field
from typing import Tuple, Optional
import numpy as np

@dataclass
class Track:
    id: int
    bbox: Tuple[int, int, int, int]
    color_hist: np.ndarray
    last_seen: int
    confidence: float
    stabilized: bool = False
    frame_count: int = 0
    exit_position: Optional[str] = None
    jersey_signature: Optional[np.ndarray] = None
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))

    def __post_init__(self):
        self.center = self._get_center(self.bbox)

    def _get_center(self, bbox):
        return np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2], dtype=np.float32)

    def predict(self):
        """Predicts the next position based on velocity."""
        dx, dy = self.velocity
        x1, y1, x2, y2 = self.bbox
        return (int(x1 + dx), int(y1 + dy), int(x2 + dx), int(y2 + dy))

    def update(self, new_bbox):
        """Updates the track with a new bounding box and updates velocity."""
        new_center = self._get_center(new_bbox)
        # Smoothing factor for velocity
        alpha = np.float32(0.6)
        current_velocity = new_center - self.center
        # Prevent casting error by ensuring all terms are float32
        self.velocity = (alpha * current_velocity + (np.float32(1.0) - alpha) * self.velocity).astype(np.float32)
        self.center = new_center
        self.bbox = new_bbox

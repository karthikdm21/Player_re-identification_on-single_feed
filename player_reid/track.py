from dataclasses import dataclass, field

import numpy as np


@dataclass
class Track:
    id: int
    bbox: tuple
    color_hist: np.ndarray
    jersey_hist: np.ndarray
    jersey_signature: np.ndarray
    last_seen: int
    hits: int = 1
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    exit_position: str | None = None

    def predict(self, frame):
        dt = frame - self.last_seen
        dx, dy = np.rint(self.velocity * dt).astype(int)
        x1, y1, x2, y2 = self.bbox
        return int(x1 + dx), int(y1 + dy), int(x2 + dx), int(y2 + dy)

    def observe(self, bbox, frame):
        # Velocity is in pixels per video frame, not per detector call.
        dt = frame - self.last_seen
        delta = np.subtract(bbox, self.bbox).reshape(2, 2).mean(axis=0)
        self.velocity = 0.6 * delta / dt + 0.4 * self.velocity
        self.bbox = bbox
        self.last_seen = frame
        self.hits += 1
        self.exit_position = None

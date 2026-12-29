import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from player_reid.features import extract_color_histogram, extract_jersey_features
from player_reid.tracker import PlayerTracker, assignments
from player_reid.video import track_video


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((64, 96, 3), (40, 150, 20), np.uint8)
        self.box = (10, 12, 30, 48)

    def test_overlap_matches_confirm_and_skips_do_not_count_as_observations(self):
        tracker = PlayerTracker()
        for frame in (0, 3, 6):
            tracker.update(frame, self.frame, [self.box])
            self.assertEqual(bool(tracker.visible(frame)), frame == 6)
        self.assertEqual(tracker.visible(8), {0: self.box})
        self.assertEqual(tracker.tracks[0].hits, 3)
        self.assertEqual(tracker.tracks[0].last_seen, 6)

    def test_reacquisition_and_expiry_after_a_gap(self):
        tracker = PlayerTracker(max_gap=6, min_hits=1)
        tracker.update(0, self.frame, [self.box])
        tracker.update(3, self.frame, [])
        self.assertEqual(tracker.visible(3), {})
        tracker.update(6, self.frame, [self.box])
        self.assertEqual(set(tracker.visible(6)), {0})
        for index in (9, 12, 15):
            tracker.update(index, self.frame, [])
        tracker.update(18, self.frame, [self.box])
        self.assertEqual(set(tracker.visible(18)), {1})

    def test_prediction_uses_elapsed_frames_without_mutating_the_observation(self):
        tracker = PlayerTracker(min_hits=1)
        tracker.update(0, self.frame, [self.box])
        tracker.update(3, self.frame, [(16, 12, 36, 48)])
        observed = tracker.tracks[0].bbox
        self.assertGreater(tracker.visible(5)[0][0], observed[0])
        self.assertEqual(tracker.tracks[0].bbox, observed)

    def test_assignment_does_not_discard_a_feasible_pair(self):
        scores = np.array([[1.0, 0.44], [0.41, 0.39]])
        self.assertEqual(set(assignments(scores, 0.4)), {(0, 1), (1, 0)})

    def test_empty_crop_has_the_same_feature_shapes(self):
        empty = (8, 8, 8, 8)
        for extract in (lambda bbox: [extract_color_histogram(self.frame, bbox)],
                        lambda bbox: extract_jersey_features(self.frame, bbox)):
            self.assertEqual([a.shape for a in extract(empty)],
                             [a.shape for a in extract(self.box)])

    def test_video_json_agree_on_skipped_and_missing_frames(self):
        with TemporaryDirectory() as run:
            source = Path(run) / "clip.avi"
            out = Path(run) / "out"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"),
                                     12, (96, 64))
            self.assertTrue(writer.isOpened())
            for _ in range(12):
                writer.write(self.frame)
            writer.release()
            observations = iter([[self.box], [self.box], [self.box], []])
            track_video(source, out, lambda _: next(observations))
            result = json.loads((out / "tracks.json").read_text())
            frames = list(result["frame_results"].values())
            self.assertEqual(len(frames), 12)
            self.assertIsNone(frames[7]["detections"])
            self.assertEqual(frames[9]["detections"], 0)
            self.assertEqual([i for i, f in enumerate(frames) if f["track_ids"]], [6, 7, 8])
            reader = cv2.VideoCapture(str(out / "tracked.mp4"))
            decoded = 0
            while reader.read()[0]:
                decoded += 1
            reader.release()
            self.assertEqual(decoded, len(frames))
            with self.assertRaisesRegex(ValueError, "Output already exists"):
                track_video(source, out, lambda _: [])
            with self.assertRaisesRegex(ValueError, "different files"):
                track_video(out / "tracked.mp4", out, lambda _: [], overwrite=True)

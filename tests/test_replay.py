"""Plumbing test for replay.py using a synthetic video and stand-in detectors
(no model files or network needed). Real accuracy needs real recordings."""

from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest

import cv2
import numpy as np

import eval_metrics
import replay

W, H, FPS, SECONDS = 640, 480, 10, 30
BOUNDS = {"h_min": 0.30, "h_max": 0.70, "v_min": 0.20, "v_max": 0.80}

LOOK_AWAY = (6.0, 10.0)      # labelled
PHONE = (15.0, 19.0)         # labelled
STRAY_PHONE = (22.0, 23.0)   # NOT labelled -> false positive
# a labelled person segment at 24-28 s is never produced -> false negative


def fake_landmarks(h_ratio: float):
    lm = [NS(x=0.5, y=0.5) for _ in range(478)]

    def eye(corners, lids, iris, ear_pts, x0, x1):
        lm[corners[0]] = NS(x=x0, y=0.41)
        lm[corners[1]] = NS(x=x1, y=0.41)
        lm[lids[0]] = NS(x=(x0 + x1) / 2, y=0.395)
        lm[lids[1]] = NS(x=(x0 + x1) / 2, y=0.425)
        lm[iris] = NS(x=x0 + h_ratio * (x1 - x0), y=0.41)
        # EAR points: p1/p2 above, p5/p4 below
        lm[ear_pts[1]] = NS(x=x0 + (x1 - x0) * 0.3, y=0.395)
        lm[ear_pts[2]] = NS(x=x0 + (x1 - x0) * 0.7, y=0.395)
        lm[ear_pts[5]] = NS(x=x0 + (x1 - x0) * 0.3, y=0.425)
        lm[ear_pts[4]] = NS(x=x0 + (x1 - x0) * 0.7, y=0.425)

    eye((33, 133), (159, 145), 468, [33, 160, 158, 133, 153, 144], 0.40, 0.46)
    eye((362, 263), (386, 374), 473, [362, 385, 387, 263, 373, 380], 0.54, 0.60)
    return lm


class FakeFace:
    def detect_for_video(self, _img, ts_ms):
        t = ts_ms / 1000.0
        h = 0.05 if LOOK_AWAY[0] <= t < LOOK_AWAY[1] else 0.5
        return NS(face_landmarks=[fake_landmarks(h)])


class FakeObjects:
    def detect_for_video(self, _img, ts_ms):
        t = ts_ms / 1000.0
        dets = []
        if PHONE[0] <= t < PHONE[1] or STRAY_PHONE[0] <= t < STRAY_PHONE[1]:
            dets.append(NS(
                categories=[NS(category_name="cell phone", score=0.9)],
                bounding_box=NS(origin_x=100, origin_y=100, width=60, height=100),
            ))
        return NS(detections=dets)


def make_video(path: Path) -> bool:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    if not writer.isOpened():
        return False
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    for _ in range(FPS * SECONDS):
        writer.write(frame)
    writer.release()
    return True


class ReplayPlumbingTests(unittest.TestCase):
    def test_end_to_end_scoring_with_stand_in_detectors(self):
        with tempfile.TemporaryDirectory() as d:
            video = Path(d) / "clip.avi"
            if not make_video(video):
                self.skipTest("OpenCV cannot write MJPG video here")
            timeline = Path(d) / "clip.timeline.csv"

            run = replay.analyze_video(
                video, BOUNDS, FakeFace(), FakeObjects(), timeline_path=timeline
            )
            self.assertEqual(run["frames"], FPS * SECONDS)
            self.assertAlmostEqual(run["duration_sec"], SECONDS, places=1)
            kinds = [k for _, k, _ in run["strikes"]]
            self.assertEqual(kinds, ["look_away", "phone", "phone"])

            segments = [
                eval_metrics.Segment(*LOOK_AWAY, "look_away"),
                eval_metrics.Segment(*PHONE, "phone"),
                eval_metrics.Segment(24.0, 28.0, "person"),
            ]
            scored = eval_metrics.score(run["strikes"], segments, run["duration_sec"])
            self.assertEqual((scored["tp"], scored["fp"], scored["fn"]), (2, 1, 1))
            self.assertLess(scored["latency_mean_sec"], 2.5)
            self.assertEqual(scored["missed"][0]["label"], "person")
            self.assertTrue(timeline.exists())
            rows = timeline.read_text().strip().splitlines()
            self.assertEqual(len(rows), FPS * SECONDS + 1)     # header + one row per frame


if __name__ == "__main__":
    unittest.main()

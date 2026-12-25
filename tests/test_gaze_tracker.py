import unittest

from eyetrack_proctor import GazeMeasurement, GazeTracker
from strike_engine import NO_FACE, ON_SCREEN

BOUNDS = {"h_min": 0.30, "h_max": 0.70, "v_min": 0.20, "v_max": 0.80}


def g(h=0.5, v=0.5, ear=0.30):
    return GazeMeasurement(h, v, ear, (0, 0), (0, 0))


class GazeTrackerTests(unittest.TestCase):
    def test_on_screen_and_off_zones(self):
        tr = GazeTracker(BOUNDS, smooth_frames=1)
        self.assertEqual(tr.step(g(0.5, 0.5), 0.0), (ON_SCREEN, False))
        self.assertEqual(tr.step(g(0.1, 0.5), 0.1)[0], "OFF_LEFT")
        self.assertEqual(tr.step(g(0.9, 0.5), 0.2)[0], "OFF_RIGHT")
        self.assertEqual(tr.step(g(0.5, 0.05), 0.3)[0], "OFF_UP")
        self.assertEqual(tr.step(g(0.5, 0.95), 0.4)[0], "OFF_DOWN")

    def test_no_face(self):
        tr = GazeTracker(BOUNDS)
        self.assertEqual(tr.step(None, 0.0), (NO_FACE, False))

    def test_short_blink_holds_zone(self):
        tr = GazeTracker(BOUNDS, smooth_frames=1)
        zone, blinking = tr.step(g(ear=0.05), 0.0)
        self.assertEqual((zone, blinking), (None, True))
        zone, blinking = tr.step(g(ear=0.05), 0.3)      # still < 0.40 s
        self.assertEqual((zone, blinking), (None, True))

    def test_long_closure_is_classified_not_ignored(self):
        tr = GazeTracker(BOUNDS, smooth_frames=1)
        tr.step(g(ear=0.05, v=0.95), 0.0)
        zone, blinking = tr.step(g(ear=0.05, v=0.95), 0.5)   # closed > 0.40 s
        self.assertFalse(blinking)
        self.assertEqual(zone, "OFF_DOWN")

    def test_blink_timer_resets_when_eyes_open(self):
        tr = GazeTracker(BOUNDS, smooth_frames=1)
        tr.step(g(ear=0.05), 0.0)
        tr.step(g(ear=0.30), 0.2)                        # eyes open again
        zone, blinking = tr.step(g(ear=0.05), 0.5)       # a NEW blink, 0 s old
        self.assertEqual((zone, blinking), (None, True))

    def test_single_outlier_frame_is_smoothed_away(self):
        tr = GazeTracker(BOUNDS, smooth_frames=5)
        for i in range(4):
            tr.step(g(0.5), i * 0.03)
        zone, _ = tr.step(g(0.05), 0.12)                 # one wild frame
        self.assertEqual(zone, ON_SCREEN)

    def test_sustained_move_gets_through_smoothing(self):
        tr = GazeTracker(BOUNDS, smooth_frames=5)
        for i in range(10):
            zone, _ = tr.step(g(0.05), i * 0.03)
        self.assertEqual(zone, "OFF_LEFT")


if __name__ == "__main__":
    unittest.main()

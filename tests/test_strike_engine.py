"""Replay synthetic timelines through StrikeEngine. Run: python -m unittest -v"""

import unittest

from strike_engine import NO_FACE, ON_SCREEN, StrikeEngine

FPS = 30


def drive(eng, t0, seconds, zone=ON_SCREEN, phone=False, people=1, gaze=True):
    """Feed `seconds` of identical frames. Returns (end_time, [(t, event), ...])."""
    out = []
    n = int(round(seconds * FPS))
    for i in range(n):
        t = t0 + i / FPS
        for ev in eng.update(t, zone, phone, people, gaze_enabled=gaze):
            out.append((t, ev))
    return t0 + n / FPS, out


class StrikeEngineTests(unittest.TestCase):
    def test_continuous_look_away_is_one_strike(self):
        eng = StrikeEngine()
        _, evs = drive(eng, 0, 20, zone="OFF_LEFT")
        self.assertEqual([e.kind for _, e in evs], ["look_away"])
        self.assertEqual(eng.warnings, 1)
        self.assertFalse(eng.cancelled)

    def test_phone_on_desk_is_one_strike(self):
        eng = StrikeEngine()
        _, evs = drive(eng, 0, 20, phone=True)
        self.assertEqual([e.kind for _, e in evs], ["phone"])

    def test_extra_person_is_one_strike(self):
        eng = StrikeEngine()
        _, evs = drive(eng, 0, 20, people=2)
        self.assertEqual([e.kind for _, e in evs], ["person"])

    def test_phone_detector_dropouts_do_not_restart_episode(self):
        eng = StrikeEngine()
        evs = []
        for i in range(300):  # detected 2 of every 3 frames
            evs += eng.update(i / FPS, ON_SCREEN, i % 3 != 0, 1)
        self.assertEqual(len(evs), 1)

    def test_phone_needs_persistence(self):
        eng = StrikeEngine()
        _, evs = drive(eng, 0, 0.1, phone=True)   # ~3 frames, well under 0.25 s
        self.assertEqual(evs, [])

    def test_blink_does_not_create_new_glance(self):
        eng = StrikeEngine()
        t = 0.0
        for _ in range(4):
            t, _e = drive(eng, t, 2.8, zone="OFF_LEFT")
            t, _e = drive(eng, t, 0.2, zone=None)   # blink: hold zone
        self.assertEqual(eng.max_same_zone, 1)
        self.assertEqual(eng.warnings, 1)

    def test_boundary_flicker_is_ignored(self):
        eng = StrikeEngine()
        evs = []
        for i in range(150):  # alternate every frame for 5 s
            zone = "OFF_LEFT" if i % 2 == 0 else ON_SCREEN
            evs += eng.update(i / FPS, zone, False, 1)
        self.assertEqual(evs, [])
        self.assertEqual(eng.max_same_zone, 0)

    def test_no_face_counts_as_look_away(self):
        eng = StrikeEngine()
        _, evs = drive(eng, 0, 5, zone=NO_FACE)
        self.assertEqual(len(evs), 1)
        self.assertEqual(evs[0][1].reason, "Face not detected in frame")

    def test_second_violation_waits_for_cooldown(self):
        eng = StrikeEngine()
        t, a = drive(eng, 0, 1.0, phone=True)
        _, b = drive(eng, t, 10, phone=True, people=2)
        evs = a + b
        self.assertEqual([e.kind for _, e in evs], ["phone", "person"])
        self.assertGreaterEqual(evs[1][0] - evs[0][0], 3.0)

    def test_three_separate_episodes_cancel_the_test(self):
        eng = StrikeEngine()
        t = 0.0
        all_evs = []
        for _ in range(3):
            t, evs = drive(eng, t, 3.0, zone="OFF_LEFT")
            all_evs += evs
            t, evs = drive(eng, t, 1.0, zone=ON_SCREEN)
            all_evs += evs
        self.assertEqual([e.warning_number for _, e in all_evs], [1, 2, 3])
        self.assertTrue(all_evs[-1][1].cancelled)
        self.assertTrue(eng.cancelled)
        self.assertIn("Gaze in OFF_LEFT", eng.cancel_reason)
        _, after = drive(eng, t, 5, phone=True)
        self.assertEqual(after, [])          # cancelled: engine is inert

    def test_gaze_ignored_while_recalibrating_but_phone_still_checked(self):
        eng = StrikeEngine()
        t, evs = drive(eng, 0, 10, zone="OFF_LEFT", gaze=False)
        self.assertEqual(evs, [])
        _, evs = drive(eng, t, 3, phone=True, gaze=False)
        self.assertEqual([e.kind for _, e in evs], ["phone"])

    def test_risk_strike_rearms_after_risk_decays(self):
        eng = StrikeEngine()
        t = 0.0
        evs_all = []

        def glance_burst(t, cycles):
            for _ in range(cycles):
                t, e1 = drive(eng, t, 1.0, zone="OFF_LEFT")   # short: never hits 1.5 s grace
                t, e2 = drive(eng, t, 0.6, zone=ON_SCREEN)
                evs_all.extend(e1 + e2)
            return t

        t = glance_burst(t, 30)                 # ~48 s of peek-and-return
        self.assertEqual([e.kind for _, e in evs_all], ["risk"])   # fires once, stays disarmed
        self.assertEqual(eng.live_risk, 100)

        t, e = drive(eng, t, 60, zone=ON_SCREEN)                    # window empties
        evs_all.extend(e)
        self.assertLessEqual(eng.live_risk, 50)

        t = glance_burst(t, 15)
        self.assertEqual([e.kind for _, e in evs_all], ["risk", "risk"])
        self.assertEqual(eng.warnings, 2)
        self.assertEqual(eng.peak_risk, 100)

    def test_reset_clears_everything(self):
        eng = StrikeEngine()
        t = 0.0
        for _ in range(3):
            t, _e = drive(eng, t, 3.0, zone="OFF_LEFT")
            t, _e = drive(eng, t, 1.0, zone=ON_SCREEN)
        self.assertTrue(eng.cancelled)
        eng.reset()
        self.assertEqual((eng.warnings, eng.cancelled, eng.live_risk, eng.peak_risk), (0, False, 0, 0))


if __name__ == "__main__":
    unittest.main()

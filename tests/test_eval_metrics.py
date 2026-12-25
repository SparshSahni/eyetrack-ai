import unittest

from eval_metrics import Segment, aggregate, score


class ScoreTests(unittest.TestCase):
    def test_true_positive_with_latency(self):
        r = score([(6.7, "look_away", "Gaze in OFF_LEFT")], [Segment(6.0, 10.0, "look_away")], 60)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (1, 0, 0))
        self.assertAlmostEqual(r["latency_mean_sec"], 0.7)
        self.assertEqual(r["precision"], 1.0)
        self.assertEqual(r["recall"], 1.0)

    def test_false_positive_outside_any_segment(self):
        r = score([(30.0, "look_away", "x")], [Segment(6.0, 10.0, "look_away")], 60)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (0, 1, 1))
        self.assertEqual(r["missed"], [{"start": 6.0, "end": 10.0, "label": "look_away"}])
        self.assertEqual(r["false_positives"][0]["time"], 30.0)

    def test_missed_segment_is_false_negative(self):
        r = score([], [Segment(5, 9, "phone"), Segment(15, 19, "person")], 60)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (0, 0, 2))
        self.assertEqual(r["recall"], 0.0)
        self.assertIsNone(r["precision"])

    def test_wrong_kind_is_false_positive_and_segment_missed(self):
        r = score([(6.0, "phone", "x")], [Segment(5, 9, "look_away")], 60)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (0, 1, 1))

    def test_risk_strike_counts_for_look_away(self):
        r = score([(8.0, "risk", "Risk score reached 100")], [Segment(5, 9, "look_away")], 60)
        self.assertEqual((r["tp"], r["fp"]), (1, 0))

    def test_extra_strike_inside_matched_segment_is_not_fp(self):
        segs = [Segment(5, 20, "look_away")]
        r = score([(6.7, "look_away", "a"), (12.0, "risk", "b")], segs, 60)
        self.assertEqual((r["tp"], r["fp"], r["extra"]), (1, 0, 1))

    def test_tolerance_after_segment_end(self):
        segs = [Segment(5, 9, "phone")]
        self.assertEqual(score([(10.5, "phone", "")], segs, 60, tolerance=2.0)["tp"], 1)
        self.assertEqual(score([(12.0, "phone", "")], segs, 60, tolerance=2.0)["fp"], 1)

    def test_fp_per_hour_uses_normal_time_only(self):
        # 100 s video, 40 s labelled -> 60 s normal; 1 FP -> 60 per hour
        segs = [Segment(10, 30, "look_away"), Segment(50, 70, "phone")]
        r = score([(80, "look_away", "")], segs, 100)
        self.assertAlmostEqual(r["normal_sec"], 60.0)
        self.assertAlmostEqual(r["fp_per_hour_normal"], 60.0)

    def test_overlapping_segments_not_double_counted(self):
        segs = [Segment(10, 30, "look_away"), Segment(20, 40, "phone")]
        r = score([], segs, 100)
        self.assertAlmostEqual(r["normal_sec"], 70.0)   # union is 10..40 = 30 s

    def test_aggregate_sums_counts(self):
        a = score([(6.5, "look_away", "")], [Segment(6, 10, "look_away")], 60)
        b = score([(30, "phone", "")], [Segment(6, 10, "look_away")], 60)
        agg = aggregate([a, b])
        self.assertEqual((agg["tp"], agg["fp"], agg["fn"]), (1, 1, 1))
        self.assertAlmostEqual(agg["precision"], 0.5)
        self.assertAlmostEqual(agg["recall"], 0.5)


if __name__ == "__main__":
    unittest.main()

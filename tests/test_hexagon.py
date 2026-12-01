import unittest

from pipeline.hexagon import DIMENSIONS, lin, overall, peak, score


def _swing(i, **kw):
    s = {"index": i, "contact_t": 3.0 * i, "wrist_kmh": 30.0, "ball_kmh": 66.0, "elbow_contact": 150.0,
         "takeback_ratio": 1.0, "forward_s": 0.3, "cog_index": 0.04, "lift": 0.6, "stance": 1.2,
         "feet": 1.8, "contact_front": 0.3, "smooth": 0.85}
    s.update(kw)
    return s


class HelpersTest(unittest.TestCase):
    def test_lin_both_directions(self):
        self.assertEqual(lin(10, 10, 20), 1.0)
        self.assertEqual(lin(20, 10, 20), 5.0)
        self.assertEqual(lin(0.05, 0.4, 0.05), 5.0)
        self.assertEqual(lin(99, 0.4, 0.05), 1.0)

    def test_peak(self):
        self.assertEqual(peak(0.3, 0.2, 0.45, 0.35), 5.0)
        self.assertEqual(peak(0.8, 0.2, 0.45, 0.35), 1.0)


class ScoreTest(unittest.TestCase):
    def test_six_dimensions_in_order(self):
        dims = score([_swing(i) for i in range(1, 6)], "side")
        self.assertEqual([d["name"] for d in dims], [n for _, n, _ in DIMENSIONS])
        for d in dims:
            self.assertIsNotNone(d["score"], d)
            self.assertGreaterEqual(d["score"], 1.0)
            self.assertLessEqual(d["score"], 5.0)
            self.assertTrue(d["basis"])

    def test_identical_swings_are_most_consistent(self):
        same = score([_swing(i) for i in range(1, 6)], "side")
        varied = score([_swing(i, wrist_kmh=15.0 + 12 * (i % 3), forward_s=0.2 + 0.15 * (i % 2)) for i in range(1, 6)], "side")
        self.assertEqual(same[0]["score"], 5.0)
        self.assertLess(varied[0]["score"], same[0]["score"])

    def test_wobbly_hips_lower_balance(self):
        steady = score([_swing(i) for i in range(1, 4)], "side")[1]["score"]
        wobbly = score([_swing(i, cog_index=0.14) for i in range(1, 4)], "side")[1]["score"]
        self.assertGreater(steady, wobbly)

    def test_faster_wrist_raises_power(self):
        slow = score([_swing(i, wrist_kmh=14.0) for i in range(1, 4)], "side")[2]["score"]
        fast = score([_swing(i, wrist_kmh=38.0) for i in range(1, 4)], "side")[2]["score"]
        self.assertGreater(fast, slow)

    def test_narrow_stance_and_still_feet_lower_footwork(self):
        good = score([_swing(i) for i in range(1, 4)], "side")[3]
        bad = score([_swing(i, stance=0.3, feet=0.4) for i in range(1, 4)], "side")[3]
        self.assertGreater(good["score"], bad["score"])
        self.assertIn("3 拍双脚站得太近", bad["basis"])

    def test_late_contact_lowers_timing(self):
        early = score([_swing(i, contact_front=0.4) for i in range(1, 4)], "side")[4]["score"]
        late = score([_swing(i, contact_front=-0.2) for i in range(1, 4)], "side")[4]["score"]
        self.assertGreater(early, late)

    def test_uneven_intervals_lower_rhythm(self):
        even = score([_swing(i) for i in range(1, 6)], "side")[5]["score"]
        uneven = score([_swing(i, contact_t=t) for i, t in enumerate([1, 2, 6, 7, 14], 1)], "side")[5]["score"]
        self.assertGreater(even, uneven)

    def test_too_few_swings_leaves_consistency_empty(self):
        dims = score([_swing(1)], "side")
        self.assertIsNone(dims[0]["score"])
        self.assertIsNotNone(dims[1]["score"])
        self.assertIsNotNone(overall(dims))

    def test_no_swings(self):
        dims = score([], "back")
        self.assertTrue(all(d["score"] is None for d in dims))
        self.assertIsNone(overall(dims))


if __name__ == "__main__":
    unittest.main()

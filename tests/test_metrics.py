import unittest

import numpy as np

from pipeline.metrics import (
    CAMERA,
    angle_deg,
    analyze_track,
    cog_level,
    detect_peaks,
    metres_per_px,
    takeback_level,
)
from pipeline.pose import Track

FPS = 30.0


def _person(n: int, shoulder_w: float = 20.0) -> np.ndarray:
    xy = np.zeros((n, 17, 2))
    base = {
        0: (640, 200), 5: (640 - shoulder_w / 2, 260), 6: (640 + shoulder_w / 2, 260),
        7: (620, 330), 8: (660, 330), 9: (610, 390), 10: (670, 390),
        11: (635, 400), 12: (645, 400), 13: (635, 500), 14: (645, 500), 15: (635, 600), 16: (645, 600),
    }
    for j, p in base.items():
        xy[:, j] = p
    for j in (1, 2, 3, 4):
        xy[:, j] = base[0]
    return xy


def _swing_track(contacts_s=(1.5,), n=150, shoulder_w=20.0) -> Track:
    xy = _person(n, shoulder_w)
    t = np.arange(n) / FPS
    wx = np.full(n, 640.0)
    for c in contacts_s:
        # Pull back to x=520 before contact, then a fast swing through to x=820.
        back = np.exp(-((t - (c - 0.35)) / 0.18) ** 2)
        wx -= 120 * back
        wx += 300 / (1 + np.exp(-(t - c) / 0.03)) - 300 / (1 + np.exp(-(t - c - 0.8) / 0.15))
    xy[:, 10, 0] = wx
    xy[:, 10, 1] = 330
    xy[:, 8, 0] = (xy[:, 6, 0] + wx) / 2
    xy[:, 8, 1] = 320
    conf = np.ones((n, 17))
    box = np.tile([600, 180, 700, 610], (n, 1)).astype(float)
    return Track(xy=xy, conf=conf, box=box, ok=np.ones(n, bool), fps=FPS, width=1280, height=720)


class GeometryTest(unittest.TestCase):
    def test_right_angle(self):
        a, b, c = np.array([[0.0, 1.0]]), np.array([[0.0, 0.0]]), np.array([[1.0, 0.0]])
        self.assertAlmostEqual(float(angle_deg(a, b, c)[0]), 90.0, places=4)

    def test_missing_point_is_nan(self):
        a = np.array([[np.nan, 1.0]])
        self.assertTrue(np.isnan(angle_deg(a, np.zeros((1, 2)), np.ones((1, 2)))[0]))

    def test_levels(self):
        self.assertEqual(cog_level(0.01), "非常稳定")
        self.assertEqual(cog_level(0.5), "非常不稳定")
        self.assertEqual(takeback_level(1.2), "充分")
        self.assertEqual(takeback_level(0.8), "正常")
        self.assertEqual(takeback_level(0.2), "不足")


class PeakTest(unittest.TestCase):
    def test_min_gap_keeps_larger(self):
        s = np.zeros(100)
        s[20], s[25], s[70] = 10, 12, 11
        self.assertEqual(detect_peaks(s, FPS, threshold=5, min_gap_s=0.5), [25, 70])

    def test_threshold(self):
        s = np.zeros(60)
        s[30] = 3
        self.assertEqual(detect_peaks(s, FPS, threshold=5), [])


class AnalyzeTest(unittest.TestCase):
    def test_counts_swings_and_reports_metrics(self):
        ana = analyze_track(_swing_track((1.5, 3.5), n=170), "forehand", view="side")
        self.assertEqual(len(ana.swings), 2)
        sw = ana.swings[0]
        self.assertAlmostEqual(sw.contact_t, 1.5, delta=0.1)
        self.assertEqual(sw.stroke, "forehand")
        self.assertGreater(sw.wrist_kmh, 20)
        self.assertLess(sw.wrist_kmh, 180)
        self.assertLess(sw.takeback_i, sw.contact_i)
        self.assertGreater(sw.follow_i, sw.contact_i)
        self.assertEqual(sw.cog_level, "非常稳定")  # hips never move
        self.assertIn(sw.takeback_level, ("充分", "正常", "不足"))
        summary = ana.public()["summary"]
        self.assertEqual(summary["n_swings"], 2)
        self.assertEqual(summary["shot_mix"], {"正手": 2})

    def test_still_player_has_no_swings(self):
        n = 90
        xy = _person(n)
        tr = Track(xy=xy, conf=np.ones((n, 17)), box=np.zeros((n, 4)), ok=np.ones(n, bool), fps=FPS, width=1280, height=720)
        self.assertEqual(analyze_track(tr).swings, [])

    def test_view_inferred_from_shoulder_width(self):
        self.assertEqual(analyze_track(_swing_track(shoulder_w=20)).view, "side")
        self.assertEqual(analyze_track(_swing_track(shoulder_w=90)).view, "back")

    def test_camera_scale_used_when_plausible(self):
        tr = _swing_track()
        # 432 px tall person on a 1280 px frame covering 8.3 m would be 2.8 m: fall back to body height.
        m, src = metres_per_px(tr, "side")
        self.assertEqual(src, "body")
        tr.width = 2800  # now 432 px × 8.3/2800 ≈ 1.28 m → camera geometry accepted
        m, src = metres_per_px(tr, "side")
        self.assertEqual(src, "camera")
        self.assertAlmostEqual(m, CAMERA["side"]["coverage_m"] / 2800)


if __name__ == "__main__":
    unittest.main()

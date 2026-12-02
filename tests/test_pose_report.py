import unittest

import numpy as np

from pipeline.pose import _fill_gaps, build_track, fix_back_laterality, select_player
from pipeline.report import DIMENSIONS, build_prompt, normalize, parse


def _cand(x1, y1, x2, y2, score=0.9, kx=None):
    row = np.zeros(56, dtype=np.float32)
    row[:5] = [x1, y1, x2, y2, score]
    for j in range(17):
        row[5 + j * 3] = kx[j] if kx is not None else (x1 + x2) / 2
        row[6 + j * 3] = y1 + (y2 - y1) * j / 16
        row[7 + j * 3] = 0.9
    return row


class SelectTest(unittest.TestCase):
    def test_prefers_big_central_person_and_keeps_identity(self):
        player = _cand(500, 200, 620, 600)
        feeder = _cand(0, 150, 60, 650)  # on the frame edge
        frames = [np.stack([feeder, player])]
        # Later the feeder becomes bigger, but the tracked player overlaps the previous box.
        big_feeder = _cand(0, 100, 300, 700)
        frames += [np.stack([big_feeder, _cand(505, 200, 625, 600)]) for _ in range(5)]
        rows = select_player(frames, 1280, 720)
        self.assertTrue(np.all(rows[:, 0] >= 500))

    def test_lost_frames_are_nan(self):
        rows = select_player([np.zeros((0, 56), np.float32), np.stack([_cand(10, 10, 100, 200)])], 1280, 720)
        self.assertTrue(np.isnan(rows[0, 4]))
        self.assertFalse(np.isnan(rows[1, 4]))


class TrackTest(unittest.TestCase):
    def test_fill_short_gaps_only(self):
        a = np.array([0, np.nan, 2, np.nan, np.nan, np.nan, np.nan, 7.0])
        out = _fill_gaps(a, max_gap=2)
        self.assertAlmostEqual(out[1], 1.0)
        self.assertTrue(np.isnan(out[4]))

    def test_build_track_masks_low_confidence(self):
        row = _cand(0, 0, 100, 100)
        row[7] = 0.05  # nose confidence
        rows = np.stack([row] * 10)
        tr = build_track(rows, 30.0, 1280, 720)
        self.assertTrue(np.isnan(tr.xy[:, 0]).all())
        self.assertFalse(np.isnan(tr.xy[:, 5]).any())

    def test_back_view_swaps_mirrored_sides(self):
        kx = [50.0] * 17
        kx[5], kx[6] = 80.0, 20.0  # left shoulder labelled on image right
        rows = np.stack([_cand(0, 0, 100, 100, kx=kx)] * 10)
        out = fix_back_laterality(rows)
        self.assertEqual(out[0, 5 + 5 * 3], 20.0)
        self.assertEqual(out[0, 5 + 6 * 3], 80.0)


class ReportTest(unittest.TestCase):
    def test_parse_fenced_and_bare(self):
        self.assertEqual(parse('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(parse('好的 {"a": 2} 完'), {"a": 2})
        self.assertIsNone(parse("no json"))

    def test_normalize_keeps_measured_scores(self):
        hexa = [{"name": n, "score": 3.0 + i * 0.2} for i, n in enumerate(DIMENSIONS)]
        hexa[5]["score"] = None
        # The model tries to override a score; it must be ignored.
        out = normalize({"summary": "不错", "score": 1, "dimensions": [{"name": "重心控制", "score": 1, "comment": "站稳"}],
                         "strengths": ["a", ""], "courses": ["正手专项"]}, hexa)
        self.assertEqual([d["name"] for d in out["dimensions"]], list(DIMENSIONS))
        self.assertEqual(out["dimensions"][1]["score"], 3.2)
        self.assertEqual(out["dimensions"][1]["comment"], "站稳")
        self.assertIsNone(out["dimensions"][5]["score"])
        self.assertEqual(out["score"], 3.4)  # mean of the five scored dimensions
        self.assertEqual(out["strengths"], ["a"])
        self.assertEqual(out["courses"][0]["name"], "正手专项")

    def test_normalize_requires_summary(self):
        with self.assertRaises(ValueError):
            normalize({"score": 3})

    def test_prompt_contains_data(self):
        view = {"view_label": "侧面", "handed_label": "右手持拍", "duration_s": 10, "detect_rate": 0.9,
                "summary": {"n_swings": 1}, "swings": [{"index": 1, "stroke_label": "正手", "contact_t": 1.2,
                "wrist_kmh": 55.0, "elbow_takeback": 90, "elbow_contact": 150, "elbow_follow": 100,
                "knee_contact": 160, "cog_level": "稳定", "takeback_level": "正常"}]}
        view["hexagon"] = [{"key": "balance", "name": "重心控制", "short": "重心", "score": 4.2, "basis": "髋部晃动约躯干的 4%"}]
        p = build_prompt([view], "forehand", "小明")
        self.assertIn("小明", p)
        self.assertIn('"分":4.2', p)
        self.assertNotIn("琪哆", p)
        self.assertIn("训练内容：正手", p)
        self.assertIn('"手腕km/h":55.0', p)


if __name__ == "__main__":
    unittest.main()

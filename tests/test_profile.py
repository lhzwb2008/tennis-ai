import unittest

import numpy as np

from pipeline import checks
from pipeline.metrics import analyze_track
from pipeline.profile import Profile
from pipeline.report import build_prompt
from tests.test_metrics import _swing_track


def _mirror_to_left(tr):
    """Move the swinging arm from the right wrist/elbow to the left ones."""
    xy = tr.xy.copy()
    xy[:, 9], xy[:, 10] = tr.xy[:, 10].copy(), tr.xy[:, 9].copy()
    xy[:, 7], xy[:, 8] = tr.xy[:, 8].copy(), tr.xy[:, 7].copy()
    tr.xy = xy
    return tr


class ProfileTest(unittest.TestCase):
    def test_parse_defaults_and_bad_values(self):
        p = Profile.parse()
        self.assertEqual((p.technique, p.backhand, p.handed, p.level, p.age), ("forehand", "two", "auto", "", "adult"))
        p = Profile.parse("auto", "x", "LEFT", "9.9", "kid")
        self.assertEqual((p.technique, p.backhand, p.handed, p.level, p.age), ("mixed", "two", "left", "", "kid"))

    def test_labels(self):
        self.assertEqual(Profile.parse("backhand", "one").technique_label, "单手反拍")
        self.assertEqual(Profile.parse("mixed", "two").technique_label, "正手 + 双手反拍")
        self.assertIsNone(Profile.parse("forehand", "one").public()["backhand_label"])


class DeclaredTest(unittest.TestCase):
    def test_declared_left_hand_follows_left_wrist(self):
        tr = _mirror_to_left(_swing_track((1.5, 3.5), n=170))
        ana = analyze_track(tr, Profile.parse("forehand", handed="left"), view="side")
        self.assertEqual(ana.handed, "left")
        self.assertEqual(ana.handed_source, "declared")
        self.assertEqual(len(ana.swings), 2)

    def test_declared_handed_overrides_detection(self):
        tr = _swing_track((1.5,))  # right wrist swings
        ana = analyze_track(tr, Profile.parse("forehand", handed="left"), view="side")
        self.assertEqual(ana.handed, "left")
        self.assertEqual(ana.swings, [])  # the left wrist never moves

    def test_backhand_kinds_and_labels(self):
        one = analyze_track(_swing_track((1.5,)), Profile.parse("backhand", "one", "right"), view="side")
        tr2 = _swing_track((1.5,))
        tr2.xy[:, 9] = tr2.xy[:, 10] + np.array([-10.0, 8.0])  # both hands on the racket
        two = analyze_track(tr2, Profile.parse("backhand", "two", "right"), view="side")
        self.assertEqual(one.swings[0].kind, "backhand_one")
        self.assertEqual(one.swings[0].stroke_label, "单手反拍")
        self.assertEqual(two.swings[0].stroke_label, "双手反拍")
        self.assertEqual(set(one.swings[0].checks), {"throat_hand", "arm_straight", "arms_open"})
        self.assertEqual(set(two.swings[0].checks), {"hands_together", "turn", "finish_high"})
        # Two-handed: the tracked hand is the midpoint of both wrists.
        np.testing.assert_allclose(two.hand_xy[40], (tr2.xy[40, 9] + tr2.xy[40, 10]) / 2)
        self.assertTrue(two.swings[0].checks["hands_together"])

    def test_serve_checks(self):
        ana = analyze_track(_swing_track((1.5,)), Profile.parse("serve", handed="right"), view="side")
        self.assertEqual(ana.swings[0].kind, "serve")
        self.assertIn("reach_high", ana.swings[0].checks)

    def test_mixed_uses_off_hand_gap(self):
        tr = _swing_track((1.5, 3.5), n=170)
        # Second swing: keep the left wrist on the racket hand through the takeback.
        sl = slice(int(2.9 * 30), int(3.6 * 30))
        tr.xy[sl, 9] = tr.xy[sl, 10] + np.array([8.0, 6.0])
        ana = analyze_track(tr, Profile.parse("mixed", handed="right"), view="side")
        self.assertEqual([s.stroke for s in ana.swings], ["forehand", "backhand"])


class ChecksTest(unittest.TestCase):
    def test_passes(self):
        self.assertTrue(checks.passes(0.3, "<=", 0.4))
        self.assertFalse(checks.passes(100, "between", (115, 178)))
        self.assertIsNone(checks.passes(None, ">=", 1))

    def test_summarize_counts(self):
        sw = [{"kind": "backhand_one", "checks": {"throat_hand": True, "arm_straight": False, "arms_open": None}},
              {"kind": "backhand_one", "checks": {"throat_hand": True, "arm_straight": True, "arms_open": None}}]
        g = checks.summarize(sw)[0]
        self.assertEqual(g["label"], "单手反拍")
        items = {i["key"]: (i["done"], i["total"]) for i in g["items"]}
        self.assertEqual(items, {"throat_hand": (2, 2), "arm_straight": (1, 2), "arms_open": (0, 0)})


class PromptTest(unittest.TestCase):
    def test_prompt_uses_declared_profile(self):
        prof = Profile.parse("backhand", "one", "left", "3.5", "kid")
        ana = analyze_track(_mirror_to_left(_swing_track((1.5,))), prof, view="side")
        self.assertEqual(len(ana.swings), 1)
        p = build_prompt([ana.public()], prof, "小刘")
        self.assertIn("单手反拍", p)
        self.assertIn("左手持拍", p)
        self.assertIn("自评水平 NTRP 3.5", p)
        self.assertIn("少儿", p)
        self.assertIn("单手反拍：看引拍时", p)
        self.assertNotIn("双手反拍：看击球时", p)

    def test_prompt_focus_falls_back_to_declared_technique(self):
        p = build_prompt([{"view_label": "侧面", "handed_label": "右手持拍", "duration_s": 1, "detect_rate": 1,
                           "summary": {}, "swings": []}], Profile.parse("serve"))
        self.assertIn("发球：看击球点", p)


if __name__ == "__main__":
    unittest.main()

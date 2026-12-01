import unittest

import numpy as np

from pipeline import brand
from pipeline.metrics import analyze_track
from pipeline.render import Renderer
from tests.test_metrics import _swing_track


class BrandTest(unittest.TestCase):
    def test_default_and_unknown_fall_back_to_qido(self):
        self.assertEqual(brand.get(None).name, "QIDO TENNIS AI")
        self.assertEqual(brand.get("nope").key, "qido")
        self.assertEqual(brand.get(" ZhangQiu ").name, "涨球乐")
        self.assertTrue(brand.get("zhangqiu").icon.is_file())

    def test_watermarks_differ_by_brand(self):
        tr = _swing_track()
        ana = analyze_track(tr, view="side")
        frame = np.full((720, 1280, 3), 90, np.uint8)
        a = Renderer(tr, ana, (1280, 720), brand="qido").draw(frame, 10)
        b = Renderer(tr, ana, (1280, 720), brand="zhangqiu").draw(frame, 10)
        hud = (slice(14, 60), slice(14, 270))
        self.assertGreater(np.abs(a[hud].astype(int) - b[hud].astype(int)).sum(), 1000)


if __name__ == "__main__":
    unittest.main()

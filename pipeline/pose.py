"""Fast 2D pose: raw YOLOv8-pose forward on GPU, own NMS, single-player tracking, smoothing.

Ultralytics' predict() spends most of its time in Python post-processing (~57 fps on the
server vs ~200 fps for the bare network), so we feed a pre-built tensor and post-process
in batch on the GPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# COCO-17 keypoints
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

LR_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]

SCORE_MIN = 0.30
KPT_MIN = 0.30
MAX_PEOPLE = 6


@dataclass
class Track:
    """Pose of the tracked player over time. Missing joints are NaN."""

    xy: np.ndarray  # (T, 17, 2) in frame pixels
    conf: np.ndarray  # (T, 17)
    box: np.ndarray  # (T, 4) x1 y1 x2 y2, NaN when lost
    ok: np.ndarray  # (T,) bool
    fps: float
    width: int
    height: int

    @property
    def n(self) -> int:
        return int(self.xy.shape[0])

    def t(self) -> np.ndarray:
        return np.arange(self.n, dtype=np.float64) / float(self.fps)


def _pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class PoseModel:
    def __init__(self, weights: str, long_side: int = 640):
        import torch
        from ultralytics import YOLO

        self.torch = torch
        self.device = _pick_device()
        self.half = self.device == "cuda"
        net = YOLO(weights).model.fuse().to(self.device).eval()
        self.net = net.half() if self.half else net.float()
        self.long_side = int(long_side)

    def input_size(self, width: int, height: int) -> tuple[int, int, int, int]:
        """(resize_w, resize_h, pad_w, pad_h) keeping aspect, padded to multiples of 32."""
        s = self.long_side / float(max(width, height))
        rw, rh = max(32, int(round(width * s))), max(32, int(round(height * s)))
        pw, ph = int(math.ceil(rw / 32) * 32), int(math.ceil(rh / 32) * 32)
        return rw, rh, pw, ph

    def infer(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        """Return per-frame candidates (K, 56): x1 y1 x2 y2 score + 17×(x, y, c) in frame pixels."""
        if not frames:
            return []
        import cv2

        torch = self.torch
        h, w = frames[0].shape[:2]
        rw, rh, pw, ph = self.input_size(w, h)
        batch = np.zeros((len(frames), ph, pw, 3), dtype=np.uint8)
        for i, f in enumerate(frames):
            batch[i, :rh, :rw] = cv2.resize(f, (rw, rh), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(batch).to(self.device, non_blocking=True)
        x = x.permute(0, 3, 1, 2)[:, [2, 1, 0]]  # BGR -> RGB
        x = (x.half() if self.half else x.float()) / 255.0
        with torch.no_grad():
            out = self.net(x)
            y = out[0] if isinstance(out, (list, tuple)) else out
            y = y.float().transpose(1, 2)  # (B, N, 56)
            results = _nms_batch(y)
        sx, sy = w / float(rw), h / float(rh)
        scaled = []
        for r in results:
            if r.shape[0]:
                r[:, [0, 2]] *= sx
                r[:, [1, 3]] *= sy
                r[:, 5::3] *= sx
                r[:, 6::3] *= sy
            scaled.append(r)
        return scaled


TOPK = 64


def _nms_batch(y) -> list[np.ndarray]:
    """Top-k on the GPU, one transfer for the whole batch, then NMS on a few dozen rows in numpy.

    Every GPU→CPU sync is expensive on the time-sliced vGPU, so per-image torch NMS was
    slower than the network itself.
    """
    import torch

    k = min(TOPK, y.shape[1])
    _, idx = torch.topk(y[:, :, 4], k, dim=1)
    top = torch.gather(y, 1, idx.unsqueeze(-1).expand(-1, -1, y.shape[2])).cpu().numpy()
    return [nms_rows(p) for p in top]


def nms_rows(pred: np.ndarray, iou_th: float = 0.6) -> np.ndarray:
    """pred (K, 56) cx cy w h score kpts, sorted by score desc → (M, 56) x1 y1 x2 y2 score kpts."""
    pred = pred[pred[:, 4] > SCORE_MIN]
    if pred.shape[0] == 0:
        return np.zeros((0, 56), dtype=np.float32)
    boxes = np.stack(
        [pred[:, 0] - pred[:, 2] / 2, pred[:, 1] - pred[:, 3] / 2, pred[:, 0] + pred[:, 2] / 2, pred[:, 1] + pred[:, 3] / 2],
        axis=1,
    )
    order = np.argsort(-pred[:, 4])
    keep: list[int] = []
    while order.size and len(keep) < MAX_PEOPLE:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        x1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        iou = inter / np.maximum(area[i] + area[rest] - inter, 1e-6)
        order = rest[iou <= iou_th]
    out = np.concatenate([boxes[keep], pred[keep, 4:]], axis=1)
    return out.astype(np.float32)


# --------------------------------------------------------------------------- tracking


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def _person_score(c: np.ndarray, width: int) -> float:
    """Prefer a big, fully visible person away from the frame edge (the edge is often the feeder)."""
    x1, y1, x2, y2, s = c[:5]
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    vis = float(np.mean(c[7::3] > KPT_MIN))
    edge = 1.0
    if x1 <= 2 or x2 >= width - 2:
        edge = 0.45
    return area * s * (0.3 + vis) * edge


def select_player(cands: list[np.ndarray], width: int, height: int) -> np.ndarray:
    """Pick one person per frame, keeping identity with IoU. Returns (T, 56) with NaN rows when lost."""
    T = len(cands)
    out = np.full((T, 56), np.nan, dtype=np.float32)
    if T == 0:
        return out
    # Seed with the most consistently dominant person over the first seconds.
    prev: np.ndarray | None = None
    lost = 0
    for t, c in enumerate(cands):
        if c.shape[0] == 0:
            lost += 1
            if lost > 8:
                prev = None
            continue
        pick = None
        if prev is not None:
            ious = [_iou(prev[:4], ci[:4]) for ci in c]
            j = int(np.argmax(ious))
            if ious[j] > 0.15:
                pick = c[j]
        if pick is None:
            scores = [_person_score(ci, width) for ci in c]
            pick = c[int(np.argmax(scores))]
        out[t] = pick
        prev = pick
        lost = 0
    return out


def _fill_gaps(a: np.ndarray, max_gap: int) -> np.ndarray:
    """Linear interpolation over NaN runs no longer than max_gap (1-D)."""
    a = a.copy()
    n = len(a)
    good = np.isfinite(a)
    if good.sum() < 2:
        return a
    idx = np.arange(n)
    filled = np.interp(idx, idx[good], a[good])
    run_start = None
    for i in range(n + 1):
        bad = i < n and not good[i]
        if bad and run_start is None:
            run_start = i
        elif not bad and run_start is not None:
            if run_start > 0 and i < n and (i - run_start) <= max_gap:
                a[run_start:i] = filled[run_start:i]
            run_start = None
    return a


def _gauss_smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.3:
        return a
    r = int(math.ceil(sigma * 2.5))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    good = np.isfinite(a)
    v = np.where(good, a, 0.0)
    num = np.convolve(v, k, mode="same")
    den = np.convolve(good.astype(np.float64), k, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        s = num / den
    s[~good] = np.nan
    return s


def fix_back_laterality(rows: np.ndarray) -> np.ndarray:
    """From behind, the anatomical left shoulder must be on the image left. Swap if labels are mirrored."""
    ls, rs = rows[:, 5 + L_SHOULDER * 3], rows[:, 5 + R_SHOULDER * 3]
    lc, rc = rows[:, 7 + L_SHOULDER * 3], rows[:, 7 + R_SHOULDER * 3]
    ok = np.isfinite(ls) & np.isfinite(rs) & (lc > 0.35) & (rc > 0.35)
    if ok.sum() < 5 or float(np.median(ls[ok] - rs[ok])) <= 4:
        return rows
    out = rows.copy()
    for a, b in LR_PAIRS:
        ca = slice(5 + a * 3, 8 + a * 3)
        cb = slice(5 + b * 3, 8 + b * 3)
        out[:, ca], out[:, cb] = rows[:, cb], rows[:, ca]
    return out


def build_track(rows: np.ndarray, fps: float, width: int, height: int) -> Track:
    T = rows.shape[0]
    ok = np.isfinite(rows[:, 4])
    kp = rows[:, 5:].reshape(T, 17, 3).astype(np.float64)
    xy = kp[:, :, :2].copy()
    conf = np.nan_to_num(kp[:, :, 2], nan=0.0)
    xy[conf < KPT_MIN] = np.nan
    gap = max(2, int(round(0.2 * fps)))
    sigma = max(0.6, fps / 30.0 * 0.9)
    for j in range(17):
        for d in (0, 1):
            col = _fill_gaps(xy[:, j, d], gap)
            xy[:, j, d] = _gauss_smooth(col, sigma)
    box = rows[:, :4].astype(np.float64)
    return Track(xy=xy, conf=conf, box=box, ok=ok, fps=float(fps), width=int(width), height=int(height))


def default_weights(root: Path) -> str:
    local = root / "models" / "yolov8n-pose.pt"
    return str(local) if local.is_file() else "yolov8n-pose.pt"

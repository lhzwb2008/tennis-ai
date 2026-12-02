"""Neon skeleton overlay: glow bones, wrist motion trail, elbow arc, live speed HUD, impact flash."""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from pipeline.brand import Brand
from pipeline.brand import get as get_brand
from pipeline.metrics import Analysis
from pipeline.pose import Track

# BGR
CYAN = (255, 225, 40)
MAGENTA = (220, 70, 255)
LIME = (90, 255, 170)
BALL = (60, 240, 230)
WHITE = (255, 255, 255)

# (a, b, colour): left limbs cyan, right limbs magenta, torso lime.
BONES = [
    (5, 7, CYAN), (7, 9, CYAN), (11, 13, CYAN), (13, 15, CYAN),
    (6, 8, MAGENTA), (8, 10, MAGENTA), (12, 14, MAGENTA), (14, 16, MAGENTA),
    (5, 6, LIME), (11, 12, LIME), (5, 11, LIME), (6, 12, LIME),
]
JOINTS = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]

TRAIL = 16
FLASH = 7

_FONTS = [
    "/usr/share/fonts/google-droid/DroidSansFallback.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
]


@lru_cache(maxsize=8)
def _font(size: int):
    from PIL import ImageFont

    for p in _FONTS:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


@lru_cache(maxsize=512)
def _sprite(text: str, size: int, color: tuple[int, int, int]) -> np.ndarray:
    """Pre-rendered RGBA text, cached because the same strings repeat every frame."""
    from PIL import Image, ImageDraw

    font = _font(size)
    x0, y0, x1, y1 = font.getbbox(text)
    w, h = max(1, x1 - x0 + 4), max(1, y1 - y0 + 4)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((2 - x0, 2 - y0), text, font=font, fill=(color[2], color[1], color[0], 255))
    return np.asarray(img)


@lru_cache(maxsize=8)
def _icon(path: Path | None, size: int) -> np.ndarray | None:
    """Brand icon as RGBA, same layout as text sprites."""
    if path is None or not path.is_file():
        return None
    from PIL import Image

    img = Image.open(path).convert("RGBA").resize((size, size), Image.LANCZOS)
    return np.asarray(img)


def _blit(dst: np.ndarray, sprite: np.ndarray, x: int, y: int) -> None:
    h, w = sprite.shape[:2]
    H, W = dst.shape[:2]
    if x >= W or y >= H or x + w <= 0 or y + h <= 0:
        return
    sx0, sy0 = max(0, -x), max(0, -y)
    x, y = max(0, x), max(0, y)
    w2, h2 = min(w - sx0, W - x), min(h - sy0, H - y)
    s = sprite[sy0:sy0 + h2, sx0:sx0 + w2]
    a = s[:, :, 3:4].astype(np.float32) / 255.0
    roi = dst[y:y + h2, x:x + w2]
    roi[:] = (roi * (1 - a) + s[:, :, 2::-1] * a).astype(np.uint8)


def text(dst, s: str, x: int, y: int, size: int, color=WHITE) -> int:
    sp = _sprite(s, size, color)
    _blit(dst, sp, x, y)
    return sp.shape[1]


def _panel(img: np.ndarray, x1, y1, x2, y2, alpha=0.55) -> None:
    H, W = img.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    roi[:] = (roi * (1 - alpha) + np.array([20, 14, 8]) * alpha).astype(np.uint8)


def speed_color(kmh: float) -> tuple[int, int, int]:
    """Green → yellow → red as wrist speed rises toward 120 km/h."""
    t = float(np.clip(kmh / 120.0, 0, 1))
    if t < 0.5:
        return (60, 255, int(80 + 350 * t))
    return (40, int(255 - 380 * (t - 0.5)), 255)


class Renderer:
    def __init__(self, track: Track, ana: Analysis, size: tuple[int, int], brand: Brand | str | None = None):
        self.track = track
        self.ana = ana
        self.size = (int(size[0]), int(size[1]))
        self.s = self.size[1] / float(track.height)
        self.brand = brand if isinstance(brand, Brand) else get_brand(brand)
        if ana.hand_xy is None:
            ana.hand_xy = track.xy[:, ana.hit_wrist]
        self.contacts = {sw.contact_i: sw for sw in ana.swings}
        self.swing_at = np.zeros(track.n, dtype=np.int32)  # swings completed so far
        for sw in ana.swings:
            self.swing_at[sw.contact_i:] = sw.index
        self.active = {}
        for sw in ana.swings:
            for i in range(sw.start_i, sw.end_i + 1):
                self.active[i] = sw
        k = np.nan_to_num(ana.kmh if ana.kmh is not None else np.zeros(track.n), nan=0.0)
        kern = np.ones(3) / 3
        self.kmh = np.convolve(k, kern, mode="same")

    def _pts(self, i: int) -> np.ndarray:
        return self.track.xy[i] * self.s

    def draw(self, frame: np.ndarray, i: int) -> np.ndarray:
        out = frame
        if (frame.shape[1], frame.shape[0]) != self.size:
            out = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        out = cv2.convertScaleAbs(out, alpha=0.86, beta=0)
        H, W = out.shape[:2]
        base = max(1.0, H / 720.0)
        p = self._pts(i)
        good = np.isfinite(p).all(axis=1)

        # Glow layer at half resolution, blurred and added.
        glow = np.zeros((H // 2, W // 2, 3), np.uint8)
        hp = p / 2.0
        th = max(4, int(7 * base))
        for a, b, col in BONES:
            if good[a] and good[b]:
                cv2.line(glow, tuple(hp[a].astype(int)), tuple(hp[b].astype(int)), col, th, cv2.LINE_AA)
        self._trail(glow, i, 0.5, int(5 * base), glow_pass=True)
        glow = cv2.GaussianBlur(glow, (0, 0), 4 * base)
        glow = cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR)
        out = cv2.add(out, glow)
        out = cv2.add(out, glow // 2)

        # Crisp core.
        core = max(2, int(2.5 * base))
        for a, b, col in BONES:
            if good[a] and good[b]:
                pa, pb = tuple(p[a].astype(int)), tuple(p[b].astype(int))
                cv2.line(out, pa, pb, col, core + 2, cv2.LINE_AA)
                cv2.line(out, pa, pb, WHITE, max(1, core - 1), cv2.LINE_AA)
        self._trail(out, i, 1.0, int(4 * base))
        r = max(3, int(4 * base))
        for j in JOINTS:
            if good[j]:
                c = tuple(p[j].astype(int))
                cv2.circle(out, c, r + 3, (30, 30, 30), -1, cv2.LINE_AA)
                cv2.circle(out, c, r + 2, CYAN if j % 2 == 1 else MAGENTA, 2, cv2.LINE_AA)
                cv2.circle(out, c, max(1, r - 2), WHITE, -1, cv2.LINE_AA)
        if good[0] and good[5] and good[6]:
            neck = ((p[5] + p[6]) / 2).astype(int)
            cv2.line(out, tuple(neck), tuple(p[0].astype(int)), LIME, core, cv2.LINE_AA)

        self._elbow_arc(out, i, base)
        self._flash(out, i, base)
        self._hud(out, i, base)
        return out

    def _trail(self, img, i: int, k: float, width: int, glow_pass: bool = False) -> None:
        lo = max(0, i - TRAIL)
        pts = self.ana.hand_xy[lo:i + 1] * self.s * k
        for j in range(1, len(pts)):
            a, b = pts[j - 1], pts[j]
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                continue
            age = (len(pts) - j) / float(TRAIL)
            col = speed_color(self.kmh[lo + j])
            fade = 1.0 - age
            col = tuple(int(c * (0.25 + 0.75 * fade)) for c in col)
            w = max(1, int(width * (0.35 + 0.9 * fade)))
            cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), col, w, cv2.LINE_AA)

    def _elbow_arc(self, img, i: int, base: float) -> None:
        ana = self.ana
        if ana.elbow is None or not np.isfinite(ana.elbow[i]):
            return
        hs, he, hw = ana.arm
        p = self._pts(i)
        if not (np.isfinite(p[[hs, he, hw]]).all()):
            return
        e = p[he]
        a1 = np.degrees(np.arctan2(*(p[hs] - e)[::-1]))
        a2 = np.degrees(np.arctan2(*(p[hw] - e)[::-1]))
        d = (a2 - a1 + 540) % 360 - 180
        rad = int(24 * base)
        cv2.ellipse(img, tuple(e.astype(int)), (rad, rad), 0, a1, a1 + d, BALL, max(2, int(2 * base)), cv2.LINE_AA)
        text(img, f"{int(round(ana.elbow[i]))}°", int(e[0] + rad + 4), int(e[1] - rad), int(18 * base), BALL)

    def _flash(self, img, i: int, base: float) -> None:
        for ci in range(i - FLASH, i + 1):
            sw = self.contacts.get(ci)
            if sw is None:
                continue
            k = (i - ci) / float(FLASH)
            p = self.ana.hand_xy[ci] * self.s
            if not np.isfinite(p).all():
                continue
            c = tuple(p.astype(int))
            rad = int((18 + 60 * k) * base)
            col = tuple(int(v * (1 - 0.7 * k)) for v in BALL)
            cv2.circle(img, c, rad, col, max(1, int((4 - 3 * k) * base)), cv2.LINE_AA)
            cv2.circle(img, c, int(rad * 0.6), WHITE, 1, cv2.LINE_AA)
            label = "击球"
            if sw.wrist_kmh:
                label += f" {int(round(sw.wrist_kmh))} km/h"
            text(img, label, c[0] + int(20 * base), c[1] - int(44 * base), int(24 * base), BALL)
            return

    def _hud(self, img, i: int, base: float) -> None:
        H, W = img.shape[:2]
        pad = int(14 * base)
        pw, ph = int(250 * base), int(118 * base)
        _panel(img, pad, pad, pad + pw, pad + ph)
        b = self.brand
        cv2.line(img, (pad, pad), (pad + pw, pad), b.accent, max(2, int(2 * base)))
        x, y = pad + int(12 * base), pad + int(10 * base)
        icon = _icon(b.icon, int(20 * base))
        if icon is not None:
            _blit(img, icon, x, y - int(1 * base))
            text(img, b.name, x + icon.shape[1] + int(6 * base), y, int(16 * base), b.title_color)
        else:
            text(img, b.name, x, y, int(15 * base), b.title_color)
        y += int(26 * base)
        v = float(self.kmh[i])
        col = speed_color(v)
        wv = text(img, f"{int(round(v)):3d}", x, y, int(38 * base), col)
        text(img, "km/h 手腕速度", x + wv + int(6 * base), y + int(16 * base), int(15 * base), (200, 200, 200))
        y += int(50 * base)
        bar_w = pw - int(24 * base)
        cv2.rectangle(img, (x, y), (x + bar_w, y + int(6 * base)), (60, 60, 60), -1)
        cv2.rectangle(img, (x, y), (x + int(bar_w * min(v / 120.0, 1.0)), y + int(6 * base)), col, -1)

        sw = self.active.get(i)
        n_done = int(self.swing_at[i])
        tag = f"第 {n_done} 拍" if n_done else "等待挥拍"
        if sw is not None:
            tag = f"第 {sw.index} 拍 · {sw.stroke_label}"
        tw = _sprite(tag, int(20 * base), WHITE).shape[1]
        bx = W - pad - tw - int(24 * base)
        _panel(img, bx, pad, W - pad, pad + int(40 * base))
        text(img, tag, bx + int(12 * base), pad + int(8 * base), int(20 * base), WHITE)


def open_encoder(path: Path, width: int, height: int, fps: float) -> subprocess.Popen:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:.3f}", "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-crf", "27",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    try:
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError as exc:
        raise RuntimeError("服务器缺少 ffmpeg，无法生成骨骼视频") from exc


def output_size(width: int, height: int, max_side: int = 1280) -> tuple[int, int]:
    """Cap the long side, keep aspect; libx264 + yuv420p need even sizes."""
    s = min(1.0, max_side / float(max(width, height)))
    w, h = int(round(width * s)), int(round(height * s))
    return max(2, w - w % 2), max(2, h - h % 2)

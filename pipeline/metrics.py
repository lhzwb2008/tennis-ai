"""Swing detection and per-swing technique metrics from a pose track.

Metrics: elbow angle (takeback → contact → follow), wrist speed in km/h
from camera geometry, centre-of-gravity stability (5 levels), takeback extent (3 levels),
swing count.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from pipeline import hexagon
from pipeline.pose import (
    L_ANKLE,
    L_ELBOW,
    L_HIP,
    L_SHOULDER,
    L_WRIST,
    NOSE,
    R_ANKLE,
    R_ELBOW,
    R_HIP,
    R_SHOULDER,
    R_WRIST,
    Track,
)

# Camera setup from the spec: distance (m) → horizontal coverage (m) at the player.
CAMERA = {
    "back": {"label": "背面", "distance_m": 4.0, "coverage_m": 5.1},
    "side": {"label": "侧面", "distance_m": 6.5, "coverage_m": 8.3},
}
STATURE_M = 1.70
MAX_KMH = 180.0

COG_LEVELS = ("非常稳定", "稳定", "一般", "不稳定", "非常不稳定")
TAKEBACK_LEVELS = ("充分", "正常", "不足")
STROKE_LABELS = {"forehand": "正手", "backhand": "反手", "overhead": "发球/高压"}


# --------------------------------------------------------------------------- geometry


def angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle ABC in degrees, vectorised over leading axis. NaN where any point is missing."""
    v1, v2 = a - b, c - b
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.sum(v1 * v2, axis=-1) / (n1 * n2)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _mid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + b) / 2.0


def _nanmedian(x, default=float("nan")) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else default


def speed_series(xy: np.ndarray, fps: float) -> np.ndarray:
    """Per-frame speed in px/s using a central difference; NaN where position is missing."""
    v = np.full(xy.shape[0], np.nan)
    if xy.shape[0] < 3:
        return v
    d = (xy[2:] - xy[:-2]) * (fps / 2.0)
    v[1:-1] = np.linalg.norm(d, axis=1)
    return v


# --------------------------------------------------------------------------- view & scale


def infer_view(track: Track) -> str:
    """Shoulder width vs torso height: wide → back camera, narrow → side camera."""
    xy = track.xy
    sw = np.abs(xy[:, L_SHOULDER, 0] - xy[:, R_SHOULDER, 0])
    sh = _mid(xy[:, L_SHOULDER], xy[:, R_SHOULDER])
    hp = _mid(xy[:, L_HIP], xy[:, R_HIP])
    th = np.abs(hp[:, 1] - sh[:, 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = sw / th
    med = _nanmedian(ratio[th > 8], 0.5)
    return "back" if med >= 0.38 else "side"


def torso_px(track: Track) -> float:
    sh = _mid(track.xy[:, L_SHOULDER], track.xy[:, R_SHOULDER])
    hp = _mid(track.xy[:, L_HIP], track.xy[:, R_HIP])
    return _nanmedian(np.linalg.norm(sh - hp, axis=1), 0.0)


def stature_px(track: Track) -> float:
    """Nose-to-ankle height plus head allowance, in pixels."""
    ank = _mid(track.xy[:, L_ANKLE], track.xy[:, R_ANKLE])
    h = np.abs(ank[:, 1] - track.xy[:, NOSE, 1]) * 1.08
    return _nanmedian(h, 0.0)


def metres_per_px(track: Track, view: str) -> tuple[float, str]:
    """Camera-geometry scale from the spec; falls back to body height if the setup clearly differs."""
    cam = CAMERA[view]
    m_px = cam["coverage_m"] / float(max(track.width, 1))
    h_px = stature_px(track)
    if h_px > 20:
        implied = h_px * m_px
        if 1.2 <= implied <= 2.1:
            return m_px, "camera"
        return STATURE_M / h_px, "body"
    return m_px, "camera"


# --------------------------------------------------------------------------- swings


@dataclass
class Swing:
    index: int
    stroke: str
    stroke_label: str
    contact_i: int
    takeback_i: int
    follow_i: int
    start_i: int
    end_i: int
    contact_t: float
    elbow_takeback: float | None
    elbow_contact: float | None
    elbow_follow: float | None
    knee_contact: float | None
    wrist_kmh: float | None
    cog_index: float | None
    cog_level: str
    takeback_ratio: float | None
    takeback_level: str
    direction: int  # +1 wrist moves to image right at contact, −1 to the left
    # Signals behind the six-dimension radar (all body-relative, in torso lengths or seconds).
    ball_kmh: float | None = None  # estimated from wrist speed
    lift: float | None = None  # wrist rise from contact to follow-through (low-to-high → topspin)
    stance: float | None = None  # ankle spread at contact
    feet: float | None = None  # mean ankle speed in the second before the takeback
    contact_front: float | None = None  # wrist ahead of hip centre at contact (side view only)
    forward_s: float | None = None  # takeback → contact
    smooth: float | None = None  # share of forward-swing frames where wrist speed keeps rising

    def public(self) -> dict:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, float):
                d[k] = round(v, 1) if k in _ONE_DECIMAL else round(v, 3)
        return d


_ONE_DECIMAL = {"elbow_takeback", "elbow_contact", "elbow_follow", "knee_contact", "wrist_kmh", "ball_kmh"}
# Racket head ≈ 2× wrist speed (longer lever from the shoulder); a groundstroke leaves the strings ≈ 1.1× head speed.
BALL_PER_WRIST = 2.2


@dataclass
class Analysis:
    view: str
    view_label: str
    handed: str
    fps: float
    duration_s: float
    m_per_px: float
    scale_source: str
    detect_rate: float
    swings: list[Swing] = field(default_factory=list)
    # per-frame series used by the renderer
    elbow: np.ndarray | None = None
    kmh: np.ndarray | None = None
    hit_wrist: int = R_WRIST

    def summary(self) -> dict:
        sw = self.swings

        def stat(key):
            vals = [getattr(s, key) for s in sw if getattr(s, key) is not None]
            if not vals:
                return None
            return {"avg": round(float(np.mean(vals)), 1), "max": round(float(np.max(vals)), 1), "min": round(float(np.min(vals)), 1)}

        def mode(key, levels):
            counts = {lv: 0 for lv in levels}
            for s in sw:
                if getattr(s, key) in counts:
                    counts[getattr(s, key)] += 1
            best = max(counts.items(), key=lambda kv: kv[1]) if sw else (None, 0)
            return {"level": best[0] if best[1] else None, "counts": counts}

        mix: dict[str, int] = {}
        for s in sw:
            mix[s.stroke_label] = mix.get(s.stroke_label, 0) + 1
        cog_vals = [s.cog_index for s in sw if s.cog_index is not None]
        tb_vals = [s.takeback_ratio for s in sw if s.takeback_ratio is not None]
        return {
            "n_swings": len(sw),
            "shot_mix": mix,
            "wrist_kmh": stat("wrist_kmh"),
            "elbow_takeback": stat("elbow_takeback"),
            "elbow_contact": stat("elbow_contact"),
            "elbow_follow": stat("elbow_follow"),
            "knee_contact": stat("knee_contact"),
            "cog": mode("cog_level", COG_LEVELS),
            "cog_level": cog_level(float(np.mean(cog_vals))) if cog_vals else None,
            "takeback": mode("takeback_level", TAKEBACK_LEVELS),
            "takeback_level": takeback_level(float(np.mean(tb_vals))) if tb_vals else None,
            "ball_kmh": stat("ball_kmh"),
        }

    def public(self) -> dict:
        swings = [s.public() for s in self.swings]
        return {
            "view": self.view,
            "view_label": self.view_label,
            "handed": self.handed,
            "handed_label": "右手持拍" if self.handed == "right" else "左手持拍",
            "fps": round(self.fps, 2),
            "duration_s": round(self.duration_s, 2),
            "m_per_px": round(self.m_per_px, 5),
            "scale_source": self.scale_source,
            "detect_rate": round(self.detect_rate, 3),
            "summary": self.summary(),
            "swings": swings,
            "hexagon": hexagon.score(swings, self.view),
        }


def cog_level(idx: float) -> str:
    """idx = vertical hip-centre wobble (std) / torso length during the swing."""
    for th, lv in zip((0.035, 0.06, 0.09, 0.13), COG_LEVELS):
        if idx < th:
            return lv
    return COG_LEVELS[-1]


def takeback_level(ratio: float) -> str:
    """ratio = how far the wrist goes behind the shoulder centre, in torso lengths."""
    if ratio >= 1.05:
        return "充分"
    if ratio >= 0.65:
        return "正常"
    return "不足"


def detect_peaks(speed: np.ndarray, fps: float, threshold: float, min_gap_s: float = 0.9) -> list[int]:
    """Local maxima above threshold, at least min_gap_s apart (keep the larger one)."""
    s = np.nan_to_num(np.asarray(speed, dtype=np.float64), nan=0.0)
    n = len(s)
    win = max(2, int(round(0.25 * fps)))
    gap = max(1, int(round(min_gap_s * fps)))
    peaks: list[int] = []
    for i in range(1, n - 1):
        if s[i] < threshold:
            continue
        lo, hi = max(0, i - win), min(n, i + win + 1)
        if s[i] < s[lo:hi].max():
            continue
        if peaks and i - peaks[-1] < gap:
            if s[i] > s[peaks[-1]]:
                peaks[-1] = i
            continue
        peaks.append(i)
    return peaks


def _infer_handed(lv: np.ndarray, rv: np.ndarray) -> str:
    l = np.nan_to_num(lv, nan=0.0)
    r = np.nan_to_num(rv, nan=0.0)
    if l.size == 0:
        return "right"
    # Compare the fast parts of each wrist's motion.
    return "left" if np.percentile(l, 97) > np.percentile(r, 97) * 1.15 else "right"


def _classify(track: Track, view: str, handed: str, ci: int, direction: int, stroke_mode: str) -> str:
    hw = R_WRIST if handed == "right" else L_WRIST
    ow = L_WRIST if handed == "right" else R_WRIST
    xy = track.xy
    if stroke_mode == "serve":
        return "overhead"
    # Overhead: hitting wrist above the head at contact.
    if np.isfinite(xy[ci, hw, 1]) and np.isfinite(xy[ci, NOSE, 1]) and xy[ci, hw, 1] < xy[ci, NOSE, 1] - 0.15 * max(torso_px(track), 1):
        return "overhead"
    if stroke_mode in ("forehand", "backhand"):
        return stroke_mode
    if view == "back":
        # From behind: a right-hander's forehand travels left → right, backhand right → left.
        fh_dir = 1 if handed == "right" else -1
        return "forehand" if direction == fh_dir else "backhand"
    # Side view: two-handed backhand keeps the off hand close to the hitting hand.
    d = np.linalg.norm(xy[ci, hw] - xy[ci, ow])
    t = max(torso_px(track), 1.0)
    if np.isfinite(d) and d < 0.35 * t:
        return "backhand"
    return "forehand"


def analyze_track(track: Track, stroke_mode: str = "auto", view: str | None = None) -> Analysis:
    fps = track.fps
    xy = track.xy
    n = track.n
    if view not in CAMERA:
        view = infer_view(track)
    torso = max(torso_px(track), 1.0)
    m_px, scale_src = metres_per_px(track, view)

    lv = speed_series(xy[:, L_WRIST], fps)
    rv = speed_series(xy[:, R_WRIST], fps)
    handed = _infer_handed(lv, rv)
    hw, he, hs = (R_WRIST, R_ELBOW, R_SHOULDER) if handed == "right" else (L_WRIST, L_ELBOW, L_SHOULDER)
    hit_v = rv if handed == "right" else lv

    elbow = angle_deg(xy[:, hs], xy[:, he], xy[:, hw])
    knee_l = angle_deg(xy[:, L_HIP], xy[:, 13], xy[:, L_ANKLE])
    knee_r = angle_deg(xy[:, R_HIP], xy[:, 14], xy[:, R_ANKLE])
    kmh = np.minimum(hit_v * m_px * 3.6, MAX_KMH * 1.2)

    # Threshold in torso-lengths per second, so it does not depend on zoom.
    norm_v = hit_v / torso
    thr = max(9.0, 0.45 * float(np.nanpercentile(norm_v, 99)) if np.isfinite(norm_v).any() else 9.0)
    peaks = detect_peaks(norm_v, fps, thr)

    sh_mid = _mid(xy[:, L_SHOULDER], xy[:, R_SHOULDER])
    hip_mid = _mid(xy[:, L_HIP], xy[:, R_HIP])
    pre = max(3, int(round(0.7 * fps)))
    post = max(3, int(round(0.55 * fps)))

    swings: list[Swing] = []
    for ci in peaks:
        lo, hi = max(0, ci - pre), min(n - 1, ci + post)
        vx = xy[min(ci + 1, n - 1), hw, 0] - xy[max(ci - 1, 0), hw, 0]
        direction = 1 if (np.isfinite(vx) and vx >= 0) else -1

        # Takeback: wrist furthest behind the shoulders, opposite to the swing direction.
        rel = (xy[lo:ci + 1, hw, 0] - sh_mid[lo:ci + 1, 0]) * direction
        if np.isfinite(rel).any():
            tb_rel = int(np.nanargmin(rel))
            ti = lo + tb_rel
            behind = -float(rel[tb_rel]) / torso
        else:
            ti, behind = max(lo, ci - int(0.3 * fps)), None
        # Follow-through: first frame after contact where speed falls below 25% of peak.
        fi = hi
        pv = hit_v[ci] if np.isfinite(hit_v[ci]) else 0.0
        for j in range(ci + 1, hi + 1):
            if np.isfinite(hit_v[j]) and hit_v[j] < 0.25 * pv:
                fi = j
                break

        # Centre of gravity: vertical hip-centre wobble over the swing.
        seg = hip_mid[ti:fi + 1, 1]
        cog_idx = float(np.nanstd(seg) / torso) if np.isfinite(seg).sum() >= 3 else None

        def at(arr, i):
            v = arr[i]
            return float(v) if np.isfinite(v) else None

        knee = np.nanmin([knee_l[ci], knee_r[ci]]) if np.isfinite([knee_l[ci], knee_r[ci]]).any() else np.nan
        # Peak wrist speed in a small window around contact.
        w0, w1 = max(0, ci - 2), min(n, ci + 3)
        win = kmh[w0:w1]
        peak_kmh = float(np.nanmax(win)) if np.isfinite(win).any() else None
        if peak_kmh is not None:
            peak_kmh = min(peak_kmh, MAX_KMH)

        def nz(v):
            return float(v) if v is not None and np.isfinite(v) else None

        lift = nz((xy[ci, hw, 1] - xy[fi, hw, 1]) / torso)
        ank = np.linalg.norm(xy[ci, L_ANKLE] - xy[ci, R_ANKLE]) / torso
        f0 = max(0, ti - int(fps))
        ank_v = np.concatenate([speed_series(xy[f0:ti + 1, L_ANKLE], fps), speed_series(xy[f0:ti + 1, R_ANKLE], fps)])
        feet = float(np.nanmean(ank_v) / torso) if np.isfinite(ank_v).sum() >= 3 else None
        front = None
        if view == "side":
            front = nz((xy[ci, hw, 0] - hip_mid[ci, 0]) * direction / torso)
        fwd = hit_v[ti:ci + 1]
        dv = np.diff(fwd[np.isfinite(fwd)])
        smooth = float(np.mean(dv > 0)) if dv.size >= 2 else None

        stroke = _classify(track, view, handed, ci, direction, stroke_mode)
        pad0, pad1 = int(0.25 * fps), int(0.35 * fps)
        swings.append(
            Swing(
                index=len(swings) + 1,
                stroke=stroke,
                stroke_label=STROKE_LABELS[stroke],
                contact_i=int(ci),
                takeback_i=int(ti),
                follow_i=int(fi),
                start_i=int(max(0, ti - pad0)),
                end_i=int(min(n - 1, fi + pad1)),
                contact_t=ci / fps,
                elbow_takeback=at(elbow, ti),
                elbow_contact=at(elbow, ci),
                elbow_follow=at(elbow, fi),
                knee_contact=float(knee) if np.isfinite(knee) else None,
                wrist_kmh=peak_kmh,
                cog_index=cog_idx,
                cog_level=cog_level(cog_idx) if cog_idx is not None else "看不清",
                takeback_ratio=behind,
                takeback_level=takeback_level(behind) if behind is not None else "看不清",
                direction=direction,
                ball_kmh=None if peak_kmh is None else min(peak_kmh * BALL_PER_WRIST, 220.0),
                lift=lift,
                stance=nz(ank),
                feet=feet,
                contact_front=front,
                forward_s=(ci - ti) / fps,
                smooth=smooth,
            )
        )

    return Analysis(
        view=view,
        view_label=CAMERA[view]["label"],
        handed=handed,
        fps=fps,
        duration_s=n / fps,
        m_per_px=m_px,
        scale_source=scale_src,
        detect_rate=float(np.mean(track.ok)) if n else 0.0,
        swings=swings,
        elbow=elbow,
        kmh=np.minimum(kmh, MAX_KMH),
        hit_wrist=hw,
    )

"""Six-dimension radar scored from measured swings (1–5, one decimal).

Scored locally so the chart shows as soon as pose detection ends and stays reproducible;
the AI only writes the comments.
"""

from __future__ import annotations

import numpy as np

# key, label, short label for the chart
DIMENSIONS = (
    ("consistency", "动作稳定性", "一致性"),
    ("balance", "重心控制", "重心"),
    ("power", "球速/旋转", "球速旋转"),
    ("footwork", "步伐移动", "步伐"),
    ("timing", "击球时机", "时机"),
    ("rhythm", "节奏连贯性", "节奏"),
)
MIN_SWINGS_FOR_SPREAD = 3


def lin(x: float, bad: float, good: float) -> float:
    """Map x linearly so `bad` → 1 and `good` → 5, clipped. Works for either direction."""
    if good == bad:
        return 3.0
    t = (x - bad) / (good - bad)
    return float(1.0 + 4.0 * min(1.0, max(0.0, t)))


def peak(x: float, ideal_lo: float, ideal_hi: float, falloff: float) -> float:
    """5 inside [ideal_lo, ideal_hi], falling to 1 at `falloff` outside it."""
    if ideal_lo <= x <= ideal_hi:
        return 5.0
    d = ideal_lo - x if x < ideal_lo else x - ideal_hi
    return lin(d, falloff, 0.0)


def _vals(swings: list[dict], key: str) -> np.ndarray:
    v = np.array([s.get(key) for s in swings if s.get(key) is not None], dtype=np.float64)
    return v[np.isfinite(v)]


def _cv(v: np.ndarray) -> float | None:
    if v.size < MIN_SWINGS_FOR_SPREAD or abs(float(np.mean(v))) < 1e-6:
        return None
    return float(np.std(v) / abs(np.mean(v)))


def _blend(parts: list[tuple[float | None, float]]) -> float | None:
    got = [(s, w) for s, w in parts if s is not None]
    if not got:
        return None
    return sum(s * w for s, w in got) / sum(w for _, w in got)


def _r1(x: float | None) -> float | None:
    return None if x is None else round(float(x), 1)


def score(swings: list[dict], view: str, speed_scale: float = 1.0) -> list[dict]:
    """swings are Swing.public() dicts from one camera view. speed_scale < 1 for children."""
    out: dict[str, tuple[float | None, str]] = {}

    # 动作稳定性：每拍之间速度、击球肘角、引拍幅度、前挥时长差多少。
    cvs = [c for c in (_cv(_vals(swings, k)) for k in ("wrist_kmh", "elbow_contact", "takeback_ratio", "forward_s")) if c is not None]
    if cvs:
        m = float(np.mean(cvs))
        out["consistency"] = (lin(m, 0.42, 0.08), f"各拍动作差异约 {m * 100:.0f}%")
    else:
        out["consistency"] = (None, f"至少 {MIN_SWINGS_FOR_SPREAD} 拍才能比较")

    # 重心控制：挥拍过程中髋部上下晃动。
    cog = _vals(swings, "cog_index")
    out["balance"] = (lin(float(np.mean(cog)), 0.15, 0.03), f"髋部晃动约躯干的 {np.mean(cog) * 100:.0f}%") if cog.size else (None, "看不清髋部")

    # 球速/旋转：手腕速度推算球速；随挥由低到高推算上旋。
    wk, lift, ball = _vals(swings, "wrist_kmh"), _vals(swings, "lift"), _vals(swings, "ball_kmh")
    p = _blend([(lin(float(np.mean(wk)), 12 * speed_scale, 40 * speed_scale) if wk.size else None, 0.7),
                (lin(float(np.mean(lift)), 0.0, 0.9) if lift.size else None, 0.3)])
    basis = f"预估球速约 {np.mean(ball):.0f} km/h" if ball.size else "看不清手腕"
    if lift.size:
        basis += "，随挥" + ("由低到高" if np.mean(lift) > 0.35 else "偏平")
    out["power"] = (p, basis)

    # 步伐移动：击球时两脚间距 + 引拍前一秒脚下有没有调整。
    st, ft = _vals(swings, "stance"), _vals(swings, "feet")
    # Stance is scored per swing so a few feet-together hits are not hidden by the average.
    # Ankle speed on real footage runs ~1–3 torso/s for players who keep adjusting.
    narrow = int(np.sum(st < 0.6)) if st.size else 0
    out["footwork"] = (
        _blend([(float(np.mean([peak(float(x), 0.9, 1.6, 0.8) for x in st])) if st.size else None, 0.5),
                (lin(float(np.mean(ft)), 0.5, 3.0) if ft.size else None, 0.5)]),
        (f"击球站位宽约 {np.mean(st):.1f} 个躯干" + (f"，{narrow} 拍双脚站得太近" if narrow else "") if st.size else "看不清脚")
        + (f"，引拍前{'有' if np.mean(ft) > 1.5 else '少有'}调整步" if ft.size else ""),
    )

    # 击球时机：侧面看击球点在身前多少；再看前挥时长是否在 0.2–0.45 秒。
    fr, fw = _vals(swings, "contact_front"), _vals(swings, "forward_s")
    front_s = lin(float(np.mean(fr)), -0.25, 0.45) if (view == "side" and fr.size) else None
    tempo_s = peak(float(np.mean(fw)), 0.2, 0.45, 0.35) if fw.size else None
    basis = []
    if front_s is not None:
        m = float(np.mean(fr))
        basis.append("击球点" + ("在身前" if m > 0.15 else "在身体侧面，可再靠前" if m > -0.05 else "偏晚、贴近身体"))
    if fw.size:
        basis.append(f"前挥约 {np.mean(fw):.2f} 秒")
    out["timing"] = (_blend([(front_s, 0.6), (tempo_s, 0.4)]), "，".join(basis) or "数据不足")

    # 节奏连贯性：两拍间隔是否均匀 + 前挥是否一路加速不停顿。
    t = np.sort(_vals(swings, "contact_t"))
    gaps = np.diff(t)
    gap_cv = _cv(gaps) if gaps.size >= 2 else None
    sm = _vals(swings, "smooth")
    out["rhythm"] = (
        _blend([(lin(gap_cv, 0.45, 0.08) if gap_cv is not None else None, 0.5),
                (lin(float(np.mean(sm)), 0.5, 0.9) if sm.size else None, 0.5)]),
        (f"两拍间隔约 {np.mean(gaps):.1f} 秒" + ("，比较均匀" if gap_cv is not None and gap_cv < 0.2 else "，有快有慢") if gaps.size >= 2 else "拍数太少")
        + (f"，前挥{'连贯' if np.mean(sm) > 0.75 else '有停顿'}" if sm.size else ""),
    )

    return [{"key": k, "name": name, "short": short, "score": _r1(out[k][0]), "basis": out[k][1]} for k, name, short in DIMENSIONS]


def overall(dims: list[dict]) -> float | None:
    v = [d["score"] for d in dims if d.get("score") is not None]
    return round(float(np.mean(v)), 1) if v else None

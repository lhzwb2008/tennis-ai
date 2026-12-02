"""Technique key points, different for forehand / one-handed backhand / two-handed backhand / serve.

Each check runs per swing on body-relative measurements (torso lengths), so it does not depend on zoom.
"""

from __future__ import annotations

# kind → [(key, label, field, op, threshold)]
CHECKS = {
    "forehand": [
        ("off_hand", "引拍时非持拍手向前伸出", "wd_takeback", ">=", 0.7),
        ("arm_extend", "击球时手臂舒展", "elbow_contact", "between", (115, 178)),
        ("finish_high", "随挥收拍到肩膀以上", "finish_height", ">=", 0.0),
    ],
    "backhand_one": [
        ("throat_hand", "引拍时非持拍手扶住拍颈", "wd_takeback", "<=", 0.5),
        ("arm_straight", "击球时持拍手臂伸直", "elbow_contact", ">=", 145),
        ("arms_open", "击球后两臂向两侧打开", "wd_follow", ">=", 1.0),
    ],
    "backhand_two": [
        ("hands_together", "击球时双手握在一起", "wd_contact", "<=", 0.4),
        ("turn", "引拍转体充分", "takeback_ratio", ">=", 0.65),
        ("finish_high", "随挥收拍到肩膀以上", "finish_height", ">=", 0.0),
    ],
    "serve": [
        ("reach_high", "击球点高过头顶", "contact_height", ">=", 0.35),
        ("arm_straight", "击球时手臂伸直", "elbow_contact", ">=", 145),
        ("knee_load", "抛球时屈膝蓄力", "knee_load", "<=", 155),
    ],
}
KIND_LABELS = {"forehand": "正手", "backhand_one": "单手反拍", "backhand_two": "双手反拍", "serve": "发球"}


def kind_of(stroke: str, backhand: str) -> str:
    if stroke == "backhand":
        return "backhand_one" if backhand == "one" else "backhand_two"
    if stroke == "overhead":
        return "serve"
    return "forehand"


def passes(value, op: str, th) -> bool | None:
    if value is None:
        return None
    if op == ">=":
        return value >= th
    if op == "<=":
        return value <= th
    lo, hi = th
    return lo <= value <= hi


def per_swing(kind: str, values: dict) -> dict[str, bool | None]:
    return {key: passes(values.get(field), op, th) for key, _, field, op, th in CHECKS[kind]}


def summarize(swings: list[dict]) -> list[dict]:
    """[{kind, label, items: [{key, label, done, total}]}] for each stroke kind present."""
    out = []
    for kind in CHECKS:
        group = [s for s in swings if s.get("kind") == kind]
        if not group:
            continue
        items = []
        for key, label, *_ in CHECKS[kind]:
            seen = [s["checks"].get(key) for s in group if s.get("checks", {}).get(key) is not None]
            items.append({"key": key, "label": label, "done": int(sum(seen)), "total": len(seen)})
        out.append({"kind": kind, "label": KIND_LABELS[kind], "n_swings": len(group), "items": items})
    return out

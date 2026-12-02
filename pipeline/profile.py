"""What the user declares before uploading. Declared values always win over detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass

TECHNIQUES = {
    "forehand": "正手",
    "backhand": "反手",
    "serve": "发球",
    "mixed": "正反手都有",
}
HANDED = {"right": "右手持拍", "left": "左手持拍", "auto": "自动判断"}
BACKHAND = {"two": "双手反拍", "one": "单手反拍"}
LEVELS = {"": "不清楚", "2.0": "2.0 入门", "2.5": "2.5 初级", "3.0": "3.0 进阶", "3.5": "3.5 中级", "4.0": "4.0 中高级", "4.5": "4.5 及以上"}
AGES = {"adult": "成人", "teen": "青少年（13–17 岁）", "kid": "少儿（12 岁及以下）"}
# Children swing slower; scale the speed thresholds so a good 10-year-old is not marked weak.
AGE_SPEED_SCALE = {"adult": 1.0, "teen": 0.85, "kid": 0.6}


def _pick(value, table: dict, default: str) -> str:
    v = (value or "").strip().lower() if isinstance(value, str) else ""
    return v if v in table else default


@dataclass(frozen=True)
class Profile:
    technique: str = "forehand"
    backhand: str = "two"
    handed: str = "auto"
    level: str = ""
    age: str = "adult"

    @classmethod
    def parse(cls, technique=None, backhand=None, handed=None, level=None, age=None) -> "Profile":
        t = (technique or "").strip().lower() if isinstance(technique, str) else ""
        if t == "auto":  # old clients
            t = "mixed"
        lv = (level or "").strip() if isinstance(level, str) else ""
        return cls(
            technique=t if t in TECHNIQUES else "forehand",
            backhand=_pick(backhand, BACKHAND, "two"),
            handed=_pick(handed, HANDED, "auto"),
            level=lv if lv in LEVELS else "",
            age=_pick(age, AGES, "adult"),
        )

    @classmethod
    def from_dict(cls, d: dict | None) -> "Profile":
        d = d or {}
        return cls.parse(d.get("technique"), d.get("backhand"), d.get("handed"), d.get("level"), d.get("age"))

    @property
    def has_backhand(self) -> bool:
        return self.technique in ("backhand", "mixed")

    @property
    def backhand_label(self) -> str:
        return BACKHAND[self.backhand]

    @property
    def technique_label(self) -> str:
        if self.technique == "backhand":
            return self.backhand_label
        if self.technique == "mixed":
            return f"正手 + {self.backhand_label}"
        return TECHNIQUES[self.technique]

    @property
    def speed_scale(self) -> float:
        return AGE_SPEED_SCALE[self.age]

    def public(self) -> dict:
        d = asdict(self)
        d.update(
            technique_label=self.technique_label,
            handed_label=HANDED[self.handed],
            backhand_label=self.backhand_label if self.has_backhand else None,
            level_label=LEVELS[self.level],
            age_label=AGES[self.age],
        )
        return d


def options() -> dict:
    """For clients that build their own form (the mini program)."""
    return {"technique": TECHNIQUES, "backhand": BACKHAND, "handed": HANDED, "level": LEVELS, "age": AGES}

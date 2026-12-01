"""Brands that share this backend. The website uses QIDO; the 涨球乐 mini program passes brand=zhangqiu."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

STATIC = Path(__file__).resolve().parents[1] / "web" / "static"


@dataclass(frozen=True)
class Brand:
    key: str
    name: str
    accent: tuple[int, int, int]  # BGR, HUD top line and title
    title_color: tuple[int, int, int]
    icon: Path | None = None


BRANDS = {
    "qido": Brand("qido", "QIDO TENNIS AI", accent=(60, 240, 230), title_color=(60, 240, 230)),
    "zhangqiu": Brand("zhangqiu", "涨球乐", accent=(166, 184, 20), title_color=(255, 255, 255), icon=STATIC / "zhangqiu-icon.png"),
}
DEFAULT = "qido"


def get(key: str | None) -> Brand:
    return BRANDS.get((key or "").strip().lower(), BRANDS[DEFAULT])

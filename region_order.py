"""Display order of experiments in all overall (multi-experiment) figures."""
from __future__ import annotations

from typing import Iterable, List

import config as cfg


def order_regions(regions: Iterable[str]) -> List[str]:
    """Sort experiment codes by config.REGION_DISPLAY_ORDER (country by country,
    north to south, whole country last). Codes not listed follow alphabetically."""
    order = [str(r) for r in (getattr(cfg, "REGION_DISPLAY_ORDER", None) or [])]
    rank = {r: i for i, r in enumerate(order)}
    regs = list(dict.fromkeys(str(r) for r in regions))
    return sorted(regs, key=lambda r: (rank.get(r, len(order)), r))


def order_cases(cases: list, key: str = "region") -> list:
    """Same order for a list of dicts carrying the experiment code under `key`."""
    pos = {r: i for i, r in enumerate(order_regions(c[key] for c in cases))}
    return sorted(cases, key=lambda c: pos[str(c[key])])

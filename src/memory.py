from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Item:
    turn_id: str
    idx: int
    speaker: str
    text: str
    date: str
    vec: np.ndarray
    uses: list[int] = field(default_factory=list)


def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def activation(uses: list[int], now: int, d: float) -> float:
    ages = np.array([now - t + 1 for t in uses], dtype=np.float64)
    if ages.size == 0 or (ages < 1).any():
        raise ValueError(f"uses must be non-empty and <= now (uses={uses}, now={now})")
    return float(np.log(np.sum(ages ** (-d))))


@dataclass
class Retrieved:
    item: Item
    sim: float
    act: float | None
    score: float


class MemoryStore:
    def __init__(self, w: float = 1.0, d: float = 0.5, tau: float = 0.5,
                 m_gate: int | None = None):
        self.w, self.d, self.tau, self.m_gate = w, d, tau, m_gate
        self.items: list[Item] = []
        self._mat: np.ndarray | None = None

    def add(self, item: Item):
        if not item.uses:
            item.uses = [item.idx]
        self.items.append(item)
        self._mat = None

    def _matrix(self) -> np.ndarray:
        if self._mat is None:
            self._mat = np.vstack([it.vec for it in self.items])
        return self._mat

    def retrieve(self, qvec: np.ndarray, now: int, k: int,
                 add_use: bool = False) -> list[Retrieved]:
        cand = [i for i, it in enumerate(self.items) if it.idx < now]
        if not cand:
            return []
        sims = self._matrix()[cand] @ qvec
        if self.m_gate is not None and self.w < 1.0 and len(cand) > self.m_gate:
            keep = sorted(range(len(cand)), key=lambda j: (-sims[j], -self.items[cand[j]].idx))[:self.m_gate]
            cand = [cand[j] for j in keep]
            sims = sims[keep]
        if self.w >= 1.0:
            acts = None
            score = minmax(sims)
        else:
            acts = np.array([activation(self.items[i].uses, now, self.d) for i in cand])
            score = self.w * minmax(sims) + (1 - self.w) * minmax(acts)
        order = sorted(range(len(cand)), key=lambda j: (-score[j], -self.items[cand[j]].idx))[:k]
        out = [Retrieved(self.items[cand[j]], float(sims[j]),
                         None if acts is None else float(acts[j]), float(score[j])) for j in order]
        if add_use:
            for r in out:
                if r.sim >= self.tau:
                    r.item.uses.append(now)
        return out

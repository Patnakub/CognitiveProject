import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.memory import Item, MemoryStore, minmax


def unit(*xs):
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


def make_store(tau=0.5):
    m = MemoryStore(w=1.0, tau=tau)
    m.add(Item("t0", 0, "user", "a", "2026-01-01", unit(1, 0, 0)))
    m.add(Item("t1", 1, "assistant", "b", "2026-01-01", unit(0, 1, 0)))
    m.add(Item("t2", 2, "user", "c", "2026-01-01", unit(1, 1, 0)))
    return m


def test_first_use_is_creation():
    m = make_store()
    assert [it.uses for it in m.items] == [[0], [1], [2]]


def test_only_past_items_are_candidates():
    m = make_store()
    got = [r.item.turn_id for r in m.retrieve(unit(1, 0, 0), now=2, k=10)]
    assert set(got) == {"t0", "t1"}


def test_ranking_by_similarity():
    m = make_store()
    got = [r.item.turn_id for r in m.retrieve(unit(1, 0, 0), now=3, k=3)]
    assert got == ["t0", "t2", "t1"]


def test_no_use_added_without_flag():
    m = make_store()
    m.retrieve(unit(1, 0, 0), now=3, k=3, add_use=False)
    assert [it.uses for it in m.items] == [[0], [1], [2]]


def test_use_added_only_above_tau():
    m = make_store(tau=0.5)
    m.retrieve(unit(1, 0, 0), now=3, k=3, add_use=True)
    assert m.items[0].uses == [0, 3]
    assert m.items[2].uses == [2, 3]
    assert m.items[1].uses == [1]


def test_use_added_only_for_top_k():
    m = make_store(tau=0.0)
    m.retrieve(unit(1, 0, 0), now=3, k=1, add_use=True)
    assert m.items[0].uses == [0, 3]
    assert m.items[2].uses == [2]


def test_minmax_constant():
    assert minmax(np.array([0.3, 0.3])).tolist() == [0.0, 0.0]

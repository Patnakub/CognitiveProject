import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.memory import Item, MemoryStore, activation


def test_single_use_one_turn_ago():
    assert activation([0], now=1, d=0.5) == pytest.approx(-0.346574, abs=1e-6)


def test_use_at_now_is_zero():
    assert activation([3], now=3, d=0.5) == pytest.approx(0.0, abs=1e-12)


def test_two_uses():
    assert activation([0, 5], now=10, d=0.5) == pytest.approx(-0.342829, abs=1e-6)


def test_three_uses_d03():
    assert activation([0, 2, 4], now=9, d=0.3) == pytest.approx(0.483207, abs=1e-6)


def test_d_zero_counts_uses():
    assert activation([0, 1, 2], now=10, d=0.0) == pytest.approx(math.log(3))


def test_invalid_uses():
    with pytest.raises(ValueError):
        activation([], now=5, d=0.5)
    with pytest.raises(ValueError):
        activation([7], now=5, d=0.5)


def test_recency_more_recent_is_higher():
    assert activation([8], now=10, d=0.5) > activation([2], now=10, d=0.5)


def test_frequency_more_uses_is_higher():
    assert activation([2, 5, 8], now=10, d=0.5) > activation([8], now=10, d=0.5)


def test_higher_decay_forgets_faster():
    assert activation([0], now=20, d=0.7) < activation([0], now=20, d=0.3)


def _store(w, tau=0.0):
    m = MemoryStore(w=w, d=0.5, tau=tau)
    v = np.array([1.0, 0.0], dtype=np.float32)
    m.add(Item("old", 0, "user", "a", "d", v))
    m.add(Item("rep", 1, "user", "b", "d", v, uses=[1, 6, 8, 9]))
    m.add(Item("far", 2, "user", "c", "d", np.array([0.0, 1.0], dtype=np.float32)))
    return m


def test_sim_only_ignores_uses():
    m = _store(w=1.0)
    r = m.retrieve(np.array([1.0, 0.0], dtype=np.float32), now=10, k=3)
    assert r[0].act is None
    assert [x.item.turn_id for x in r][:2] == ["rep", "old"]


def test_activation_breaks_similarity_tie():
    m = _store(w=0.5)
    r = m.retrieve(np.array([1.0, 0.0], dtype=np.float32), now=10, k=3)
    assert r[0].item.turn_id == "rep"
    assert r[0].act > r[1].act


def test_act_only_ranks_by_activation():
    m = _store(w=0.0)
    r = m.retrieve(np.array([1.0, 0.0], dtype=np.float32), now=10, k=3)
    acts = [x.act for x in r]
    assert acts == sorted(acts, reverse=True)
    assert r[0].item.turn_id == "rep"


def test_question_retrieval_does_not_change_activation():
    m = _store(w=0.5)
    q = np.array([1.0, 0.0], dtype=np.float32)
    before = [list(it.uses) for it in m.items]
    m.retrieve(q, now=10, k=3, add_use=False)
    assert [it.uses for it in m.items] == before


def test_gate_keeps_dissimilar_high_activation_item_out():
    q = np.array([1.0, 0.0], dtype=np.float32)
    m = MemoryStore(w=0.0, d=0.5, tau=0.0, m_gate=2)
    m.add(Item("a", 0, "user", "a", "d", np.array([1.0, 0.0], dtype=np.float32)))
    m.add(Item("b", 1, "user", "b", "d", np.array([0.9, 0.436], dtype=np.float32)))
    m.add(Item("greet", 2, "user", "c", "d", np.array([0.0, 1.0], dtype=np.float32),
               uses=[2, 5, 6, 7, 8, 9]))
    got = [r.item.turn_id for r in m.retrieve(q, now=10, k=3)]
    assert "greet" not in got
    ungated = MemoryStore(w=0.0, d=0.5, tau=0.0)
    for it in m.items:
        ungated.add(Item(it.turn_id, it.idx, it.speaker, it.text, it.date, it.vec, uses=list(it.uses)))
    assert ungated.retrieve(q, now=10, k=3)[0].item.turn_id == "greet"


def test_gate_reranks_by_activation_within_matches():
    q = np.array([1.0, 0.0], dtype=np.float32)
    m = MemoryStore(w=0.0, d=0.5, tau=0.0, m_gate=2)
    m.add(Item("best_sim", 0, "user", "a", "d", np.array([1.0, 0.0], dtype=np.float32)))
    m.add(Item("often_used", 1, "user", "b", "d", np.array([0.9, 0.436], dtype=np.float32),
               uses=[1, 7, 8, 9]))
    assert m.retrieve(q, now=10, k=2)[0].item.turn_id == "often_used"

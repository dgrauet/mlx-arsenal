"""Tests for the position-ordered dLLM commit rules (frontier run, prefix budget)."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_arsenal._typing import item_int
from mlx_arsenal.diffusion import frontier_transfer, prefix_budget_transfer, threshold_transfer


def _frontier_reference(conf: np.ndarray, mask: np.ndarray, threshold: float) -> np.ndarray:
    """NumPy transcription of "Fast at the Frontier" `_transfer_rules` with
    `ahead_threshold=inf`, `fallback="frontier"` (MIT, commit 8c9d149)."""
    ok = mask & ~(conf < threshold)
    run = np.cumprod((~mask | ok).astype(np.int32), axis=1).astype(bool)
    tr = mask & run
    need = mask.any(1) & ~tr.any(1)
    leftmost = mask.astype(np.int32).argmax(1)
    for b in np.nonzero(need)[0]:
        tr[b, leftmost[b]] = True
    return tr & mask


def _prefix_budget_reference(cost: np.ndarray, writable: np.ndarray, budget: float) -> np.ndarray:
    """NumPy transcription of SGLang PR #55181 `PrefixBudget`."""
    L = cost.shape[1]
    positions = np.arange(L)[None]
    frontier = np.where(writable, positions, L).min(axis=1, keepdims=True)
    prefix_cost = np.where(writable, cost, 0.0).astype(np.float64).cumsum(axis=1)
    return writable & ((prefix_cost <= budget) | (positions == frontier))


def _case(seed: int, B: int = 6, L: int = 40, p_mask: float = 0.6):
    rng = np.random.default_rng(seed)
    conf = rng.uniform(0.0, 1.0, (B, L)).astype(np.float32) ** 0.25  # skewed toward 1
    mask = rng.uniform(size=(B, L)) < p_mask
    mask[0] = False  # a row with nothing to commit
    return conf, mask


# --- frontier_transfer -------------------------------------------------------


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("threshold", [0.5, 0.8, 0.95])
def test_frontier_matches_reference(seed, threshold):
    conf, mask = _case(seed)
    out = np.array(frontier_transfer(mx.array(conf), mx.array(mask), threshold))
    np.testing.assert_array_equal(out, _frontier_reference(conf, mask, threshold))


def test_frontier_commits_the_confident_run_only():
    conf = mx.array([[0.99, 0.97, 0.50, 0.99, 0.99]])
    cand = mx.array([[True, True, True, True, True]])
    assert frontier_transfer(conf, cand, 0.9).tolist() == [[True, True, False, False, False]]
    # threshold_transfer also commits the confident tokens ahead of the gap.
    assert threshold_transfer(conf, cand, 0.9).tolist() == [[True, True, False, True, True]]


def test_frontier_falls_back_to_the_leftmost_candidate():
    conf = mx.array([[0.2, 0.1, 0.8, 0.3]])
    cand = mx.array([[False, True, True, True]])
    assert frontier_transfer(conf, cand, 0.9).tolist() == [[False, True, False, False]]
    # threshold_transfer falls back to the most confident candidate instead.
    assert threshold_transfer(conf, cand, 0.9).tolist() == [[False, False, True, False]]


def test_frontier_fallback_does_not_extend_into_a_confident_run():
    conf = mx.array([[0.2, 0.99, 0.99]])
    cand = mx.array([[True, True, True]])
    assert frontier_transfer(conf, cand, 0.9).tolist() == [[True, False, False]]


def test_frontier_run_skips_non_candidates():
    conf = mx.array([[0.0, 0.95, 0.0, 0.95, 0.1, 0.99]])
    cand = mx.array([[False, True, False, True, True, True]])
    assert frontier_transfer(conf, cand, 0.9).tolist() == [[False, True, False, True, False, False]]


def test_frontier_strict_comparison():
    conf = mx.array([[0.9, 0.9]])
    cand = mx.array([[True, True]])
    assert frontier_transfer(conf, cand, 0.9).tolist() == [[True, True]]
    assert frontier_transfer(conf, cand, 0.9, strict=True).tolist() == [[True, False]]


def test_frontier_empty_row_commits_nothing():
    conf = mx.array([[0.99, 0.99], [0.99, 0.99]])
    cand = mx.array([[False, False], [False, True]])
    assert frontier_transfer(conf, cand, 0.5).tolist() == [[False, False], [False, True]]


def test_frontier_nan_confidence_stops_the_run():
    conf = mx.array([[0.99, float("nan"), 0.99]])
    cand = mx.array([[True, True, True]])
    assert frontier_transfer(conf, cand, 0.9).tolist() == [[True, False, False]]


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_frontier_accepts_half_precision(dtype):
    conf = mx.array([[0.99, 0.5, 0.99]]).astype(dtype)
    cand = mx.array([[True, True, True]])
    assert frontier_transfer(conf, cand, 0.9).tolist() == [[True, False, False]]


def test_frontier_rejects_bad_arguments():
    conf, cand = mx.zeros((1, 3)), mx.ones((1, 3)).astype(mx.bool_)
    with pytest.raises(ValueError, match="threshold"):
        frontier_transfer(conf, cand, 1.5)
    with pytest.raises(ValueError, match="rank 2"):
        frontier_transfer(mx.zeros((3,)), mx.ones((3,)).astype(mx.bool_), 0.5)
    with pytest.raises(ValueError, match="bool"):
        frontier_transfer(conf, mx.ones((1, 3)), 0.5)
    with pytest.raises(ValueError, match="shape"):
        frontier_transfer(conf, mx.ones((1, 4)).astype(mx.bool_), 0.5)


# --- prefix_budget_transfer --------------------------------------------------


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("budget", [0.0, 0.3, 1.0, 5.0])
def test_prefix_budget_matches_reference(seed, budget):
    conf, mask = _case(seed)
    cost = -np.log(conf)
    out = np.array(prefix_budget_transfer(mx.array(cost), mx.array(mask), budget))
    np.testing.assert_array_equal(out, _prefix_budget_reference(cost, mask, budget))


def test_prefix_budget_includes_the_last_position_and_equality():
    cost = mx.array([[0.25, 0.25, 0.5, 0.25]])
    cand = mx.array([[True, True, True, True]])
    assert prefix_budget_transfer(cost, cand, 1.0).tolist() == [[True, True, True, False]]
    assert prefix_budget_transfer(cost, cand, 0.75).tolist() == [[True, True, False, False]]


def test_prefix_budget_does_not_resume_after_the_cut():
    cost = mx.array([[0.1, 5.0, 0.0, 0.0]])
    cand = mx.array([[True, True, True, True]])
    assert prefix_budget_transfer(cost, cand, 1.0).tolist() == [[True, False, False, False]]


def test_prefix_budget_always_commits_the_leftmost_candidate():
    cost = mx.array([[0.0, 9.0, 0.1]])
    cand = mx.array([[False, True, True]])
    assert prefix_budget_transfer(cost, cand, 1.0).tolist() == [[False, True, False]]


def test_prefix_budget_ignores_non_candidate_costs():
    cost = mx.array([[0.2, 100.0, 0.2, 0.2]])
    cand = mx.array([[True, False, True, True]])
    assert prefix_budget_transfer(cost, cand, 0.5).tolist() == [[True, False, True, False]]


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_prefix_budget_non_finite_cost_stops_the_prefix(bad):
    cost = mx.array([[0.1, bad, 0.0], [bad, 0.0, 0.0]])
    cand = mx.array([[True, True, True], [True, True, True]])
    out = prefix_budget_transfer(cost, cand, 1.0).tolist()
    assert out == [[True, False, False], [True, False, False]]


def test_prefix_budget_empty_row_commits_nothing():
    cost = mx.zeros((1, 3))
    cand = mx.zeros((1, 3)).astype(mx.bool_)
    assert not mx.any(prefix_budget_transfer(cost, cand, 1.0)).item()


def test_prefix_budget_sums_in_float32():
    # 4096 candidates of cost 1/64: a bf16 running sum stalls far below 64.
    L = 4096
    cost = mx.full((1, L), 1.0 / 64.0).astype(mx.bfloat16)
    cand = mx.ones((1, L)).astype(mx.bool_)
    out = prefix_budget_transfer(cost, cand, 32.0)
    assert item_int(mx.sum(out)) == 2048


def test_prefix_budget_rejects_bad_arguments():
    cost, cand = mx.zeros((1, 3)), mx.ones((1, 3)).astype(mx.bool_)
    for bad in (-0.1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="budget"):
            prefix_budget_transfer(cost, cand, bad)
    with pytest.raises(ValueError, match="bool"):
        prefix_budget_transfer(cost, mx.ones((1, 3)), 0.5)

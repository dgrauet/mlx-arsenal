"""Tests for hindsight_correct and hindsight_node_weight (HINT, arXiv 2612.02624)."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_arsenal._typing import array_from_any
from mlx_arsenal.diffusion import hindsight_correct, hindsight_node_weight

NODES = [0.9, 0.82, 0.6, 0.55, 0.3]  # uneven grid, sigma_a ... sigma_b


def _arrays(shape: tuple[int, ...], seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.normal(size=shape) for _ in range(3)]


def _replay(
    x_a: np.ndarray, m_a: np.ndarray, m_b: np.ndarray, nodes: list[float], midpoint: bool
) -> np.ndarray:
    """Float64 transcription of the paper's replay (Eq. 1 with the outputs of Eq. 4)."""
    sa, sb = nodes[0], nodes[-1]
    x = x_a.copy()
    for s0, s1 in zip(nodes[:-1], nodes[1:]):
        s = 0.5 * (s0 + s1) if midpoint else s0
        w = (s - sa) / (sb - sa)
        x = x + (s1 - s0) * ((1 - w) * m_a + w * m_b)
    return x


def _mx(*arrays: np.ndarray) -> list[mx.array]:
    return [array_from_any(a.astype(np.float32)) for a in arrays]


class TestHindsightCorrect:
    def test_matches_midpoint_replay(self):
        x_a, m_a, m_b = _arrays((2, 6, 4), seed=0)
        ref = _replay(x_a, m_a, m_b, NODES, midpoint=True)
        xa, ma, mb = _mx(x_a, m_a, m_b)
        out = hindsight_correct(xa, xa, ma, mb, NODES[0], NODES[-1], guard=None)
        assert np.allclose(np.array(out), ref, atol=1e-5)

    def test_node_weight_matches_node_replay(self):
        x_a, m_a, m_b = _arrays((2, 6, 4), seed=1)
        ref = _replay(x_a, m_a, m_b, NODES, midpoint=False)
        xa, ma, mb = _mx(x_a, m_a, m_b)
        w = hindsight_node_weight(NODES)
        out = hindsight_correct(xa, xa, ma, mb, NODES[0], NODES[-1], weight=w, guard=None)
        assert 0.0 < w < 0.5
        assert np.allclose(np.array(out), ref, atol=1e-5)

    def test_exact_for_linear_velocity(self):
        # dx/dsigma = c0 + c1 * sigma: the trapezoid rule integrates it exactly.
        c0, c1 = _arrays((1, 8), seed=2)[:2]
        sa, sb = NODES[0], NODES[-1]
        x_a = np.zeros((1, 8))
        exact = x_a + c0 * (sb - sa) + 0.5 * c1 * (sb**2 - sa**2)
        m_a, m_b = c0 + c1 * sa, c0 + c1 * sb
        reused = x_a + (sb - sa) * m_a
        xa, xb, ma, mb = _mx(x_a, reused, m_a, m_b)
        out = np.array(hindsight_correct(xa, xb, ma, mb, sa, sb, guard=None))
        assert np.allclose(out, exact, atol=1e-5)
        assert not np.allclose(reused, exact, atol=1e-2)

    def test_guard_withholds_per_sample(self):
        # Reuse from x_a = 2 with m_a = 1 over [1, 0] reaches x_b = 1. The correction
        # moves sample 0 by 5 % in L1 and sample 1 by 20 %.
        x_a = np.full((2, 4, 4), 2.0)
        m_a = np.ones((2, 4, 4))
        m_b = np.empty((2, 4, 4))
        m_b[0], m_b[1] = 0.9, 0.6  # x_plus = 2 - 0.5 * (1 + m_b)
        xa, xb, ma, mb = _mx(x_a, x_a - m_a, m_a, m_b)
        out = np.array(hindsight_correct(xa, xb, ma, mb, 1.0, 0.0))
        assert np.allclose(out[0], 1.05)
        assert np.allclose(out[1], 1.0)  # x_b, not x_a
        free = np.array(hindsight_correct(xa, xb, ma, mb, 1.0, 0.0, guard=None))
        assert np.allclose(free[1], 1.2)
        loose = np.array(hindsight_correct(xa, xb, ma, mb, 1.0, 0.0, guard=0.25))
        assert np.allclose(loose[1], 1.2)

    @pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
    def test_guard_reduces_in_float32(self, dtype):
        # 2^20 elements per sample: a bf16 or fp16 axis reduction saturates or overflows.
        n = 1 << 20
        xa = mx.full((2, n), 3.0, dtype=dtype)
        ma = mx.zeros((2, n), dtype=dtype)
        mb = mx.concatenate(
            [mx.full((1, n), -0.3, dtype=dtype), mx.full((1, n), -1.5, dtype=dtype)]
        )
        out = hindsight_correct(xa, xa, ma, mb, 1.0, 0.0).astype(mx.float32)
        assert out.shape == (2, n)
        assert mx.allclose(out[0], mx.array(3.15), atol=2e-2).item()  # 5 %: applied
        assert mx.allclose(out[1], mx.array(3.0)).item()  # 25 %: withheld

    def test_zero_state_withholds_a_nonzero_correction(self):
        z = mx.zeros((1, 8))
        out = hindsight_correct(z, z, mx.ones((1, 8)), mx.ones((1, 8)), 1.0, 0.5)
        assert mx.array_equal(out, z).item()

    def test_zero_interval_returns_x_a(self):
        x_a, m_a, m_b = _arrays((1, 8), seed=3)
        xa, ma, mb = _mx(x_a, m_a, m_b)
        out = hindsight_correct(xa, xa, ma, mb, 0.5, 0.5)
        assert mx.array_equal(out, xa).item()

    def test_ascending_sigmas(self):
        x_a, m_a, m_b = _arrays((1, 8), seed=4)
        nodes = [0.1, 0.3, 0.35, 0.8]
        ref = _replay(x_a, m_a, m_b, nodes, midpoint=True)
        xa, ma, mb = _mx(x_a, m_a, m_b)
        out = hindsight_correct(xa, xa, ma, mb, nodes[0], nodes[-1], guard=None)
        assert np.allclose(np.array(out), ref, atol=1e-5)

    @pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
    def test_keeps_dtype(self, dtype):
        xa, ma, mb = (a.astype(dtype) for a in _mx(*_arrays((1, 4, 4), seed=5)))
        assert hindsight_correct(xa, xa, ma, mb, 0.9, 0.5).dtype == dtype
        assert hindsight_correct(xa, xa, ma, mb, 0.9, 0.5, guard=None).dtype == dtype

    def test_runs_under_compile(self):
        xa, ma, mb = _mx(*_arrays((2, 4, 4), seed=6))
        xb = xa + (0.5 - 0.9) * ma
        fn = mx.compile(lambda a, b, c, d: hindsight_correct(a, b, c, d, 0.9, 0.5))
        assert mx.allclose(fn(xa, xb, ma, mb), hindsight_correct(xa, xb, ma, mb, 0.9, 0.5)).item()

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"weight": -0.1}, "weight"),
            ({"weight": 1.5}, "weight"),
            ({"guard": -0.1}, "guard"),
        ],
    )
    def test_rejects_bad_arguments(self, kwargs, match):
        z = mx.zeros((1, 4))
        with pytest.raises(ValueError, match=match):
            hindsight_correct(z, z, z, z, 1.0, 0.5, **kwargs)

    def test_rejects_mismatched_shapes(self):
        z = mx.zeros((1, 4))
        with pytest.raises(ValueError, match="shape"):
            hindsight_correct(z, z, z, mx.zeros((1, 5)), 1.0, 0.5)


class TestHindsightNodeWeight:
    def test_single_step_is_zero(self):
        assert hindsight_node_weight([0.8, 0.6]) == 0.0

    @pytest.mark.parametrize("n", [2, 3, 5, 8])
    def test_uniform_grid(self, n):
        nodes = np.linspace(1.0, 0.2, n + 1).tolist()
        assert hindsight_node_weight(nodes) == pytest.approx((n - 1) / (2 * n))

    def test_ascending_equals_descending_mirror(self):
        up = [0.1, 0.3, 0.35, 0.8]
        down = [1 - s for s in up]
        assert hindsight_node_weight(up) == pytest.approx(hindsight_node_weight(down))

    @pytest.mark.parametrize("nodes", [[], [0.5], [0.9, 0.5, 0.6], [0.9, 0.9, 0.5]])
    def test_rejects_bad_nodes(self, nodes):
        with pytest.raises(ValueError, match="sigmas"):
            hindsight_node_weight(nodes)

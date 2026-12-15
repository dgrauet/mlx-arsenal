"""Tests for the UniPC multistep solver.

``tests/data/unipc_golden.npz`` holds trajectories produced by diffusers
0.37.1 ``UniPCMultistepScheduler`` in float64 on a toy model,
``model(x, i) = 0.3 * cos(i) * x + 0.1 * sin(i + arange(x.size))``, for six
configurations, together with the ``(alpha, sigma)`` grid diffusers used.
The ``flow_o3_bh1`` grid ends with a zero-length step (diffusers
``final_sigmas_type="sigma_min"`` on flow sigmas), which is left out.
"""

import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mlx_arsenal.diffusion import (
    UniPCMultistepScheduler,
    euler_step,
    unipc_weights,
    x0_from_model_output,
)

GOLDEN = np.load(Path(__file__).parent / "data" / "unipc_golden.npz")

CONFIGS: dict[str, dict[str, Any]] = {
    "flow_o2_bh2": {"prediction_type": "flow", "order": 2},
    "vpred_o2_bh2": {"prediction_type": "v_prediction", "order": 2},
    "flow_o3_bh1": {
        "prediction_type": "flow",
        "order": 3,
        "solver_type": "bh1",
        "disable_corrector": (2,),
        "lower_order_final": False,
    },
    "flow_o3_bh2": {"prediction_type": "flow", "order": 3},
    "eps_o3_lower": {"prediction_type": "epsilon", "order": 3},
    "eps_o3_nolower": {"prediction_type": "epsilon", "order": 3, "lower_order_final": False},
}


def _toy(x: np.ndarray, i: int) -> np.ndarray:
    return 0.3 * np.cos(i) * x + 0.1 * np.sin(i + np.arange(x.size, dtype=np.float64)).reshape(
        x.shape
    )


def _flow_grid(n: int, hi: float = 0.9, lo: float = 0.1) -> list[float]:
    return np.linspace(hi, lo, n + 1).tolist()


# --- parity with diffusers -------------------------------------------------


@pytest.mark.parametrize("name", list(CONFIGS))
def test_matches_diffusers_trajectory(name):
    cfg = dict(CONFIGS[name])
    prediction_type = cfg.pop("prediction_type")
    alphas, sigmas = GOLDEN[f"{name}/alphas"].tolist(), GOLDEN[f"{name}/sigmas"].tolist()
    traj = GOLDEN[f"{name}/traj"]
    if sigmas[-1] == sigmas[-2]:
        alphas, sigmas, traj = alphas[:-1], sigmas[:-1], traj[:-1]
    assert len(traj) >= 5
    sched = UniPCMultistepScheduler(alphas, sigmas, **cfg)
    x = mx.array(GOLDEN["x_init"]).astype(mx.float32)
    for i, want in enumerate(traj):
        m = mx.array(_toy(np.array(x, dtype=np.float64), i)).astype(mx.float32)
        x0 = x0_from_model_output(m, x, alphas[i], sigmas[i], prediction_type=prediction_type)
        x = sched.step(x0, x)
        scale = float(np.abs(want).max())
        np.testing.assert_allclose(
            np.array(x), want, rtol=0, atol=1e-5 * scale, err_msg=f"step {i}"
        )


# --- x0 conversion -----------------------------------------------------------


def test_x0_conversions():
    x = mx.array([[1.0, -2.0, 0.5]])
    m = mx.array([[0.2, 0.4, -1.0]])
    a, s = 0.8, 0.6
    np.testing.assert_allclose(
        x0_from_model_output(m, x, a, s, prediction_type="flow"), x - s * m, rtol=1e-6
    )
    np.testing.assert_allclose(
        x0_from_model_output(m, x, a, s, prediction_type="v_prediction"), a * x - s * m, rtol=1e-6
    )
    np.testing.assert_allclose(
        x0_from_model_output(m, x, a, s, prediction_type="epsilon"), (x - s * m) / a, rtol=1e-6
    )
    np.testing.assert_array_equal(x0_from_model_output(m, x, a, s, prediction_type="sample"), m)


def test_x0_conversion_rejects_unknown_type_and_zero_alpha():
    x = mx.zeros((1, 2))
    with pytest.raises(ValueError, match="prediction_type"):
        x0_from_model_output(x, x, 0.5, 0.5, prediction_type="score")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="alpha"):
        x0_from_model_output(x, x, 0.0, 1.0, prediction_type="epsilon")


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
def test_x0_conversion_keeps_dtype(dtype):
    x = mx.ones((1, 4)).astype(dtype)
    assert x0_from_model_output(x, x, 0.7, 0.3, prediction_type="flow").dtype == dtype


# --- weights -----------------------------------------------------------------


def test_order1_predictor_is_ddim():
    a_s, s_s, a_t, s_t = 0.6, 0.8, 0.8, 0.6
    w_x, w_hist, w_t = unipc_weights(a_t, s_t, [a_s], [s_s])
    assert w_x == pytest.approx(s_t / s_s)
    assert w_hist == pytest.approx([a_t - a_s * s_t / s_s])
    assert w_t == 0.0


def test_weights_reproduce_constant_data():
    # With a constant prediction x0 and x = a_s * x0 + s_s * eps, the update gives
    # a_t * x0 + s_t * eps.
    alphas, sigmas = [0.5, 0.4, 0.3], [0.5, 0.6, 0.7]
    for corrector in (False, True):
        for solver_type in ("bh1", "bh2"):
            w_x, w_hist, w_t = unipc_weights(
                0.7, 0.3, alphas, sigmas, corrector=corrector, solver_type=solver_type
            )
            assert w_x == pytest.approx(0.3 / 0.5)  # noise part: sigma_t / sigma_s
            assert w_x * 0.5 + sum(w_hist) + w_t == pytest.approx(0.7)  # data part: alpha_t


def test_order2_predictor_uses_half_rho():
    a = [0.5, 0.4]
    s = [0.5, 0.6]
    a_t, s_t = 0.6, 0.4
    lam = lambda al, si: math.log(al / si)  # noqa: E731
    h = lam(a_t, s_t) - lam(a[0], s[0])
    rk = (lam(a[1], s[1]) - lam(a[0], s[0])) / h
    b_h = math.expm1(-h)
    w_x, w_hist, _ = unipc_weights(a_t, s_t, a, s)
    assert w_hist[1] == pytest.approx(-a_t * b_h * 0.5 / rk)
    assert w_hist[0] == pytest.approx(-a_t * math.expm1(-h) + a_t * b_h * 0.5 / rk)


def test_corrector_weight_on_new_prediction_is_nonzero():
    _, _, w_t = unipc_weights(0.6, 0.4, [0.5], [0.5], corrector=True)
    h = math.log(0.6 / 0.4) - math.log(0.5 / 0.5)
    assert w_t == pytest.approx(-0.6 * math.expm1(-h) * 0.5)


def test_predictor_to_zero_sigma_returns_the_data_prediction():
    for solver_type in ("bh1", "bh2"):
        w_x, w_hist, w_t = unipc_weights(1.0, 0.0, [0.5, 0.4], [0.5, 0.6], solver_type=solver_type)
        assert (w_x, w_hist, w_t) == (0.0, [1.0, 0.0], 0.0)


def test_corrector_to_zero_sigma_is_rejected():
    with pytest.raises(ValueError, match="sigma_t"):
        unipc_weights(1.0, 0.0, [0.5], [0.5], corrector=True)


def test_pure_noise_start_uses_the_infinite_step_limit():
    # alpha = 0 at the newest history node (flow at sigma = 1).
    w_x, w_hist, w_t = unipc_weights(0.2, 0.8, [0.0], [1.0])
    assert (w_x, w_hist, w_t) == (pytest.approx(0.8), [pytest.approx(0.2)], 0.0)
    for solver_type in ("bh1", "bh2"):
        w_x, w_hist, w_t = unipc_weights(
            0.2, 0.8, [0.0], [1.0], corrector=True, solver_type=solver_type
        )
        assert (w_x, w_hist, w_t) == (pytest.approx(0.8), [pytest.approx(0.1)], pytest.approx(0.1))


def test_older_pure_noise_nodes_are_dropped():
    with_noise = unipc_weights(0.4, 0.6, [0.2, 0.0], [0.8, 1.0])
    order1 = unipc_weights(0.4, 0.6, [0.2], [0.8])
    assert with_noise[0] == pytest.approx(order1[0])
    assert with_noise[1] == pytest.approx([order1[1][0], 0.0])


def test_weights_reject_bad_arguments():
    with pytest.raises(ValueError, match="solver_type"):
        unipc_weights(0.6, 0.4, [0.5], [0.5], solver_type="bh3")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="history"):
        unipc_weights(0.6, 0.4, [], [])
    with pytest.raises(ValueError, match="history"):
        unipc_weights(0.6, 0.4, [0.5, 0.4], [0.5])
    with pytest.raises(ValueError, match="sigma"):
        unipc_weights(0.6, 0.4, [0.5], [0.0])


# --- scheduler ---------------------------------------------------------------


def _error(order: int, n: int, *, corrector: bool = True) -> float:
    """Float64 error of the scheduler's update rule on dx/dsigma = -x, sigma from 0.9 to 0.1."""
    sigmas = _flow_grid(n)
    alphas = [1.0 - s for s in sigmas]
    x, hist, last, last_order = 1.0, [], None, 0
    for i in range(n):
        x0 = x + sigmas[i] * x  # flow velocity v = -x
        if last is not None and corrector:
            w_x, w_hist, w_t = unipc_weights(
                alphas[i],
                sigmas[i],
                alphas[i - last_order : i][::-1],
                sigmas[i - last_order : i][::-1],
                corrector=True,
            )
            x = w_x * last + sum(w * m for w, m in zip(w_hist, hist)) + w_t * x0
        hist = [x0, *hist[: order - 1]]
        p = min(order, len(hist))
        w_x, w_hist, _ = unipc_weights(
            alphas[i + 1],
            sigmas[i + 1],
            alphas[i - p + 1 : i + 1][::-1],
            sigmas[i - p + 1 : i + 1][::-1],
        )
        last, last_order = x, p
        x = w_x * x + sum(w * m for w, m in zip(w_hist, hist))
    return abs(x - math.exp(sigmas[0] - sigmas[-1]))


def test_scheduler_matches_the_float64_recurrence():
    sigmas = _flow_grid(12)
    sched = UniPCMultistepScheduler.from_flow_sigmas(sigmas, order=3, lower_order_final=False)
    x = mx.array([[1.0]], dtype=mx.float32)
    for s in sigmas[:-1]:
        x = sched.step(x0_from_model_output(-x, x, 1.0 - s, s, prediction_type="flow"), x)
    assert abs(x.item() - math.exp(0.8)) == pytest.approx(_error(3, 12), abs=2e-6)


def test_order1_without_corrector_is_flow_euler():
    sigmas = _flow_grid(6)
    sched = UniPCMultistepScheduler.from_flow_sigmas(sigmas, order=1, disable_corrector=range(6))
    x = mx.array(np.random.default_rng(1).standard_normal((2, 5)).astype(np.float32))
    y = x
    for i, s in enumerate(sigmas[:-1]):
        v = mx.cos(x * (i + 1))
        x = sched.step(x0_from_model_output(v, x, 1.0 - s, s, prediction_type="flow"), x)
        vy = mx.cos(y * (i + 1))
        y = euler_step(y, y - s * vy, s, sigmas[i + 1])
    np.testing.assert_allclose(np.array(x), np.array(y), rtol=1e-5, atol=1e-6)


def test_higher_order_is_more_accurate():
    e1, e2, e3 = _error(1, 32), _error(2, 32), _error(3, 32)
    assert e2 < e1 / 5
    assert e3 < e2 / 1.5


@pytest.mark.parametrize(
    ("order", "corrector", "low", "high"),
    [
        (1, False, 1.8, 2.2),  # first order
        (1, True, 3.5, 4.5),  # second order
        (2, False, 3.2, 4.5),  # second order
        (2, True, 6.5, 9.0),  # third order
    ],
)
def test_convergence_rate(order, corrector, low, high):
    rate = _error(order, 32, corrector=corrector) / _error(order, 64, corrector=corrector)
    assert low < rate < high


def test_disable_corrector_indexes_the_previous_step():
    sigmas = _flow_grid(4)
    base = UniPCMultistepScheduler.from_flow_sigmas(sigmas, order=1)
    only0 = UniPCMultistepScheduler.from_flow_sigmas(sigmas, order=1, disable_corrector=(0,))
    none = UniPCMultistepScheduler.from_flow_sigmas(sigmas, order=1, disable_corrector=range(4))
    x = mx.array([[1.0]])

    def two_steps(sched: UniPCMultistepScheduler) -> float:
        y = sched.step(
            x0_from_model_output(-x, x, 1 - sigmas[0], sigmas[0], prediction_type="flow"), x
        )
        # The second call corrects y (step 0's result) unless 0 is disabled.
        z = sched.step(
            x0_from_model_output(-y, y, 1 - sigmas[1], sigmas[1], prediction_type="flow"), y
        )
        return float(np.array(z)[0, 0])

    assert two_steps(only0) == pytest.approx(two_steps(none))
    assert two_steps(base) != pytest.approx(two_steps(none), abs=1e-7)


def test_final_step_to_zero_returns_scaled_prediction():
    sigmas = [0.8, 0.4, 0.0]
    sched = UniPCMultistepScheduler.from_flow_sigmas(sigmas, order=3, solver_type="bh1")
    x = mx.array([[0.3, -1.2]])
    x = sched.step(mx.array([[1.0, 2.0]]), x)
    x0 = mx.array([[5.0, -7.0]])
    out = sched.step(x0, x)
    np.testing.assert_allclose(np.array(out), np.array(x0), rtol=1e-6)


def test_flow_grid_starting_at_pure_noise_is_finite():
    sigmas = np.linspace(1.0, 0.0, 9).tolist()
    for solver_type in ("bh1", "bh2"):
        sched = UniPCMultistepScheduler.from_flow_sigmas(sigmas, order=3, solver_type=solver_type)
        x = mx.array([[1.0, -0.5]])
        for s in sigmas[:-1]:
            x = sched.step(x0_from_model_output(-x, x, 1.0 - s, s, prediction_type="flow"), x)
            assert np.isfinite(np.array(x)).all()
        assert sched.step_index == 8


def test_step_index_and_reset():
    sigmas = _flow_grid(3)
    sched = UniPCMultistepScheduler.from_flow_sigmas(sigmas)
    assert sched.step_index == 0
    x = mx.array([[1.0]])
    first = sched.step(x, x)
    assert sched.step_index == 1
    sched.step(x, first)
    sched.reset()
    assert sched.step_index == 0
    np.testing.assert_array_equal(np.array(sched.step(x, x)), np.array(first))


def test_stepping_past_the_last_node_raises():
    sched = UniPCMultistepScheduler.from_flow_sigmas([0.5, 0.0])
    x = mx.array([[1.0]])
    sched.step(x, x)
    with pytest.raises(IndexError, match="reset"):
        sched.step(x, x)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
def test_step_keeps_dtype(dtype):
    sched = UniPCMultistepScheduler.from_flow_sigmas(_flow_grid(3))
    x = mx.ones((1, 4)).astype(dtype)
    for _ in range(3):
        x = sched.step(x * 0.5, x)
        assert x.dtype == dtype


def test_step_rejects_shape_mismatch():
    sched = UniPCMultistepScheduler.from_flow_sigmas(_flow_grid(3))
    with pytest.raises(ValueError, match="shape"):
        sched.step(mx.zeros((1, 3)), mx.zeros((1, 4)))


@pytest.mark.parametrize(
    ("alphas", "sigmas", "kw", "match"),
    [
        ([0.5, 0.6], [0.5], {}, "length"),
        ([0.5], [0.5], {}, "two"),
        ([0.5, 0.6], [0.5, 0.5], {}, "decreasing"),
        ([0.5, 0.6], [0.4, 0.5], {}, "decreasing"),
        ([0.5, 0.6], [0.5, 0.4], {"order": 0}, "order"),
        ([0.5, 0.6], [0.5, 0.4], {"order": 4}, "order"),
        ([0.5, 0.6], [0.5, 0.4], {"solver_type": "heun"}, "solver_type"),
        ([0.5, -0.1], [0.5, 0.4], {}, "alphas"),
        ([0.5, 0.6], [0.5, -0.4], {}, "sigmas"),
    ],
)
def test_scheduler_rejects_bad_arguments(alphas, sigmas, kw, match):
    with pytest.raises(ValueError, match=match):
        UniPCMultistepScheduler(alphas, sigmas, **kw)

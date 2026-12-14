"""Stateless samplers and guidance primitives for diffusion denoising."""

from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx


def euler_step(x: mx.array, x0: mx.array, sigma: float, sigma_next: float) -> mx.array:
    """Single stateless Euler step on an ``x0``-prediction model.

    Implements ``x_{t-1} = x + (sigma_next - sigma) * (x - x0) / sigma``.
    When ``sigma == 0`` the current sample is already clean, so ``x0`` is
    returned directly.

    Args:
        x: Current noisy sample.
        x0: Predicted clean sample.
        sigma: Current noise level.
        sigma_next: Next noise level.

    Returns:
        Updated sample at ``sigma_next``.
    """
    if sigma == 0:
        return x0
    d = (x - x0) / sigma
    return x + (sigma_next - sigma) * d


def hindsight_correct(
    x_a: mx.array,
    x_b: mx.array,
    m_a: mx.array,
    m_b: mx.array,
    sigma_a: float,
    sigma_b: float,
    *,
    weight: float = 0.5,
    guard: float | None = 0.1,
) -> mx.array:
    """Re-integrate a skipped interval once the next real model output is known.

    HINT (arXiv 2612.02624). A step-skipping cache evaluates the model at
    step ``a``, covers the following steps with a reused or forecast output,
    and evaluates again at step ``b``. The state ``x_b`` it reached was
    integrated without knowing ``m_b``. This function rewinds to ``x_a`` and
    integrates ``[sigma_a, sigma_b]`` again with both real outputs::

        x_plus = x_a + (sigma_b - sigma_a) * ((1 - weight) * m_a + weight * m_b)

    With ``weight=0.5`` this is the trapezoid rule, which is what the
    paper's step-by-step replay with midpoint interpolation adds up to on
    flow Euler, for any step spacing. The loop then takes step ``b`` from
    the returned state with ``m_b``. It costs no model evaluation; the
    caller keeps ``x_a`` and ``m_a`` from the previous evaluation.

    The correction is withheld, per sample, when it moves the state by more
    than ``guard`` in relative L1 norm: ``sum|x_plus - x_b| > guard *
    sum|x_b|`` over all axes but the first. Those samples keep ``x_b``.

    ``m_b`` was evaluated at the uncorrected ``x_b``, not at the returned
    state; the paper accepts this. The method is defined for at least one
    skipped step between ``a`` and ``b``. Under classifier-free guidance,
    pass the guided outputs the sampler integrates.

    Args:
        x_a: State at the previous evaluated step ``a``, batch first.
        x_b: State the loop reached at step ``b``, same shape.
        m_a: Model output (velocity ``dx/dsigma``) evaluated at step ``a``.
        m_b: Model output evaluated at step ``b``, from ``x_b``.
        sigma_a: Noise level of step ``a``.
        sigma_b: Noise level of step ``b``.
        weight: Share of ``m_b`` in ``[0, 1]``. ``0.5`` for caches that
            reuse the last output. For caches that forecast, the paper
            interpolates at the step nodes instead of the midpoints, which
            is :func:`hindsight_node_weight` of the nodes.
        guard: Relative L1 bound above which a sample keeps ``x_b``
            (the paper uses 0.1 on flow Euler), or ``None`` to always
            correct.

    Returns:
        The corrected state at ``sigma_b``, in the dtype of ``x_a``.
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must be in [0, 1], got {weight}")
    if guard is not None and guard < 0:
        raise ValueError(f"guard must be non-negative or None, got {guard}")
    if not (x_a.shape == x_b.shape == m_a.shape == m_b.shape):
        raise ValueError(
            f"x_a, x_b, m_a, m_b must share one shape, got {tuple(x_a.shape)}, "
            f"{tuple(x_b.shape)}, {tuple(m_a.shape)}, {tuple(m_b.shape)}"
        )
    h = sigma_b - sigma_a
    x_plus = (x_a + (h * (1.0 - weight)) * m_a + (h * weight) * m_b).astype(x_a.dtype)
    if guard is None:
        return x_plus
    # Per sample, in float32: bf16 and fp16 reductions saturate or overflow.
    axes = tuple(range(1, x_a.ndim)) or None
    xb32 = x_b.astype(mx.float32)
    moved = mx.sum(mx.abs(x_plus.astype(mx.float32) - xb32), axis=axes, keepdims=True)
    size = mx.sum(mx.abs(xb32), axis=axes, keepdims=True)
    return mx.where(moved <= guard * size, x_plus, x_b.astype(x_a.dtype))


def hindsight_node_weight(sigmas: Sequence[float]) -> float:
    """``weight`` for :func:`hindsight_correct` when interpolating at the step nodes.

    For caches that forecast (SoftCache, TaylorSeer), HINT replays each step
    ``i`` with the output interpolated at the step's own noise level
    ``sigma_i``, not at its midpoint. Over the whole interval that weighs
    ``m_b`` by ``sum((sigma_{i+1} - sigma_i) * (sigma_i - sigma_a)) /
    (sigma_b - sigma_a)**2``: ``0`` for a single step, ``(n - 1) / (2 n)``
    for ``n`` uniform steps, always below ``0.5``.

    Args:
        sigmas: The nodes ``sigma_a, ..., sigma_b`` of the interval, at
            least two, strictly monotonic.

    Returns:
        The share of ``m_b``, in ``[0, 0.5)``.
    """
    nodes = [float(s) for s in sigmas]
    steps = [s1 - s0 for s0, s1 in zip(nodes[:-1], nodes[1:])]
    if not steps or not (all(d > 0 for d in steps) or all(d < 0 for d in steps)):
        raise ValueError(f"sigmas must hold at least two strictly monotonic nodes, got {nodes}")
    span = nodes[-1] - nodes[0]
    return sum(d * (s - nodes[0]) for d, s in zip(steps, nodes)) / (span * span)


def classifier_free_guidance(
    cond: mx.array,
    uncond: mx.array,
    scale: float | mx.array,
) -> mx.array:
    """Apply classifier-free guidance.

    Returns ``uncond + scale * (cond - uncond)``. A ``scale`` of ``1.0``
    yields the conditioned prediction, ``0.0`` the unconditioned one, and
    values greater than ``1.0`` amplify the conditioning signal.

    Args:
        cond: Conditioned prediction.
        uncond: Unconditioned prediction (same shape as ``cond``).
        scale: Guidance scale; an array broadcasting against ``cond`` gives
            per-token scales (e.g.
            :func:`~mlx_arsenal.diffusion.trajectory_guidance_scale`).

    Returns:
        Guided prediction.
    """
    return uncond + scale * (cond - uncond)

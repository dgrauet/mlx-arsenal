"""UniPC multistep predictor-corrector solver on a caller-supplied noise grid.

Reference: *UniPC: A Unified Predictor-Corrector Framework for Fast Sampling
of Diffusion Models* (Zhao et al., arXiv 2302.04867). Behaviour follows the
data-prediction ``B(h)`` variant of diffusers ``UniPCMultistepScheduler``
(Apache-2.0), including its fixed ``rho = 1/2`` for the order-2 predictor and
the order-1 corrector.

The solver works on predictions of the clean sample ``x0`` and on a grid of
``(alpha, sigma)`` pairs with ``x = alpha * x0 + sigma * noise``, so one
implementation serves flow matching (``alpha = 1 - sigma``) and
variance-preserving schedules (``alpha = sqrt(alphas_cumprod)``). Building
the grid and converting the model output are the caller's job;
:func:`x0_from_model_output` covers the usual parameterisations.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from typing import Literal

import mlx.core as mx
import numpy as np

SolverType = Literal["bh1", "bh2"]
PredictionType = Literal["flow", "v_prediction", "epsilon", "sample"]

_SOLVER_TYPES = ("bh1", "bh2")
_MAX_ORDER = 3


def x0_from_model_output(
    model_output: mx.array,
    sample: mx.array,
    alpha: float,
    sigma: float,
    *,
    prediction_type: PredictionType,
) -> mx.array:
    """Convert a model output to a prediction of the clean sample.

    With ``sample = alpha * x0 + sigma * noise``:

    - ``"flow"``: velocity ``noise - x0``, ``x0 = sample - sigma * v``
      (assumes ``alpha = 1 - sigma``).
    - ``"v_prediction"``: ``v = alpha * noise - sigma * x0``,
      ``x0 = alpha * sample - sigma * v``.
    - ``"epsilon"``: ``x0 = (sample - sigma * eps) / alpha``.
    - ``"sample"``: the model output is already ``x0``.

    Args:
        model_output: Raw model output (the guided one when CFG is used).
        sample: Noisy sample the model was evaluated on.
        alpha: Signal scale at the current node.
        sigma: Noise scale at the current node.
        prediction_type: Parameterisation of ``model_output``.

    Returns:
        The ``x0`` prediction, in the dtype of ``model_output``.

    Raises:
        ValueError: On an unknown ``prediction_type``, or ``alpha == 0`` with
            ``"epsilon"``.
    """
    if prediction_type == "flow":
        return sample - sigma * model_output
    if prediction_type == "v_prediction":
        return alpha * sample - sigma * model_output
    if prediction_type == "epsilon":
        if alpha == 0:
            raise ValueError("alpha must be non-zero to recover x0 from an epsilon prediction")
        return (sample - sigma * model_output) / alpha
    if prediction_type == "sample":
        return model_output
    raise ValueError(
        "prediction_type must be 'flow', 'v_prediction', 'epsilon' or 'sample', "
        f"got {prediction_type!r}"
    )


def unipc_weights(
    alpha_t: float,
    sigma_t: float,
    alphas_hist: Sequence[float],
    sigmas_hist: Sequence[float],
    *,
    corrector: bool = False,
    solver_type: SolverType = "bh2",
) -> tuple[float, list[float], float]:
    """Linear weights of one UniPC update toward the node ``(alpha_t, sigma_t)``.

    The update starts from the sample ``x`` at the newest history node and
    uses the ``x0`` predictions ``m_0, m_1, ...`` made at the history nodes
    (newest first). The solver order is the history length::

        x_t = w_x * x + sum_i w_hist[i] * m_i + w_t * m_t

    For the predictor ``w_t`` is ``0.0``. For the corrector ``m_t`` is the
    prediction made at the target node, on the predictor's result.

    Nodes with infinite log-SNR are handled as limits:

    - ``sigma_t == 0`` (predictor only): ``x_t = alpha_t * m_0``.
    - ``alpha == 0`` at the newest history node (pure noise, e.g. flow
      matching at ``sigma = 1``): the predictor is the first-order step
      ``sigma_t / sigma_s * x + alpha_t * m_0`` and the corrector averages
      the two predictions, ``sigma_t / sigma_s * x + alpha_t * (m_0 + m_t) / 2``
      (the ``bh2`` limit, used for ``bh1`` too).
    - Older history nodes with ``alpha == 0`` are ignored (weight ``0.0``).

    Args:
        alpha_t: Signal scale at the target node, ``> 0``.
        sigma_t: Noise scale at the target node, ``>= 0``.
        alphas_hist: Signal scales at the history nodes, newest first.
        sigmas_hist: Noise scales at the history nodes, newest first, ``> 0``.
        corrector: Return the corrector (UniC) weights instead of the
            predictor (UniP) ones.
        solver_type: ``"bh1"`` (``B(h) = h``) or ``"bh2"``
            (``B(h) = e^h - 1``).

    Returns:
        ``(w_x, w_hist, w_t)`` with ``len(w_hist) == len(alphas_hist)``.

    Raises:
        ValueError: On an unknown ``solver_type``, an empty or mismatched
            history, non-positive history sigmas or ``alpha_t``, a corrector
            toward ``sigma_t == 0``, or two nodes with the same log-SNR.
    """
    if solver_type not in _SOLVER_TYPES:
        raise ValueError(f"solver_type must be 'bh1' or 'bh2', got {solver_type!r}")
    n = len(alphas_hist)
    if n == 0 or n != len(sigmas_hist):
        raise ValueError(
            f"history needs matching, non-empty alphas and sigmas, got {n} and {len(sigmas_hist)}"
        )
    if any(s <= 0 for s in sigmas_hist):
        raise ValueError(f"history sigma values must be > 0, got {list(sigmas_hist)}")
    if alpha_t <= 0 or sigma_t < 0:
        raise ValueError(
            f"target node needs alpha_t > 0 and sigma_t >= 0, got {alpha_t} and {sigma_t}"
        )

    a0, s0 = float(alphas_hist[0]), float(sigmas_hist[0])
    w_hist = [0.0] * n
    ratio = sigma_t / s0
    if sigma_t == 0:
        if corrector:
            raise ValueError(
                "the corrector needs sigma_t > 0: no prediction is made at a noise-free node"
            )
        w_hist[0] = float(alpha_t)
        return 0.0, w_hist, 0.0
    if a0 == 0:
        if corrector:
            w_hist[0] = 0.5 * alpha_t
            return ratio, w_hist, 0.5 * alpha_t
        w_hist[0] = float(alpha_t)
        return ratio, w_hist, 0.0

    lam0 = math.log(a0 / s0)
    h = math.log(alpha_t / sigma_t) - lam0
    if h == 0:
        raise ValueError("target and newest history node have the same log-SNR")
    # Older nodes with a finite log-SNR; `used` keeps their position in the history.
    used = [i for i in range(1, n) if alphas_hist[i] > 0]
    rks = [(math.log(alphas_hist[i] / sigmas_hist[i]) - lam0) / h for i in used]
    if any(r == 0 for r in rks):
        raise ValueError("two history nodes have the same log-SNR")

    hh = -h
    h_phi_1 = math.expm1(hh)
    b_h = hh if solver_type == "bh1" else h_phi_1
    order = len(used) + 1
    nodes = [*rks, 1.0]
    rows, b = [], []
    h_phi_k, factorial = h_phi_1 / hh - 1.0, 1.0
    for i in range(1, order + 1):
        rows.append([r ** (i - 1) for r in nodes])
        b.append(h_phi_k * factorial / b_h)
        factorial *= i + 1
        h_phi_k = h_phi_k / hh - 1.0 / factorial

    if corrector:
        rhos = [0.5] if order == 1 else np.linalg.solve(np.array(rows), np.array(b)).tolist()
        rho_t = rhos[-1]
    else:
        if order == 1:
            rhos = []
        elif order == 2:
            rhos = [0.5]
        else:
            rhos = np.linalg.solve(np.array(rows)[:-1, :-1], np.array(b)[:-1]).tolist()
        rho_t = 0.0

    scale = -alpha_t * b_h
    w_hist[0] = -alpha_t * h_phi_1 - scale * rho_t
    for i, rho, rk in zip(used, rhos, rks):
        w_hist[i] = scale * rho / rk
        w_hist[0] -= w_hist[i]
    return ratio, w_hist, scale * rho_t


class UniPCMultistepScheduler:
    """UniPC predictor-corrector on a fixed ``(alphas, sigmas)`` grid.

    The grid has one entry per node, the last one being where sampling ends
    (``sigma = 0`` for a full denoise), so ``N + 1`` nodes give ``N`` steps
    and ``N`` model calls. Each :meth:`step` takes the ``x0`` prediction made
    at the current node: it first corrects the current sample with it (the
    corrector reuses that prediction, so it costs no model call), then
    predicts the sample at the next node. The first steps run at orders
    1, 2, ... until ``order`` predictions are available.

    Example (flow matching)::

        sigmas = get_sampling_sigmas(20, shift=5.0)  # 21 nodes, ends at 0
        sched = UniPCMultistepScheduler.from_flow_sigmas(sigmas)
        for sigma in sigmas[:-1]:
            v = model(x, sigma)
            x0 = x0_from_model_output(v, x, 1 - sigma, sigma, prediction_type="flow")
            x = sched.step(x0, x)

    Evaluate the model on the sample returned by the previous :meth:`step`
    and pass that same sample back: the corrected sample stays internal to
    the scheduler, as in diffusers.

    Args:
        alphas: Signal scale per node, ``>= 0``.
        sigmas: Noise scale per node, ``>= 0`` and strictly decreasing.
        order: Solver order, 1 to 3. Order 2 is the usual choice for guided
            sampling.
        solver_type: ``"bh1"`` or ``"bh2"``.
        lower_order_final: Cap the order by the number of steps left, which
            stabilises the last steps of short schedules.
        disable_corrector: Step indices whose result is not corrected (the
            corrector that would run at the start of step ``i + 1`` is
            skipped when ``i`` is listed).

    Raises:
        ValueError: On mismatched or too-short grids, negative values,
            non-decreasing sigmas, or an unsupported order or solver type.
    """

    def __init__(
        self,
        alphas: Sequence[float],
        sigmas: Sequence[float],
        *,
        order: int = 2,
        solver_type: SolverType = "bh2",
        lower_order_final: bool = True,
        disable_corrector: Collection[int] = (),
    ) -> None:
        if len(alphas) != len(sigmas):
            raise ValueError(
                f"alphas and sigmas must have the same length, got {len(alphas)} and {len(sigmas)}"
            )
        if len(sigmas) < 2:
            raise ValueError("the grid needs at least two nodes")
        if any(a < 0 for a in alphas):
            raise ValueError("alphas must be >= 0")
        if any(s < 0 for s in sigmas):
            raise ValueError("sigmas must be >= 0")
        if any(b >= a for a, b in zip(sigmas[:-1], sigmas[1:])):
            raise ValueError("sigmas must be strictly decreasing")
        if not 1 <= order <= _MAX_ORDER:
            raise ValueError(f"order must be between 1 and {_MAX_ORDER}, got {order}")
        if solver_type not in _SOLVER_TYPES:
            raise ValueError(f"solver_type must be 'bh1' or 'bh2', got {solver_type!r}")
        self.alphas = [float(a) for a in alphas]
        self.sigmas = [float(s) for s in sigmas]
        self.order = order
        self.solver_type: SolverType = solver_type
        self.lower_order_final = lower_order_final
        self.disable_corrector = frozenset(disable_corrector)
        self.reset()

    @classmethod
    def from_flow_sigmas(
        cls,
        sigmas: Sequence[float],
        *,
        order: int = 2,
        solver_type: SolverType = "bh2",
        lower_order_final: bool = True,
        disable_corrector: Collection[int] = (),
    ) -> UniPCMultistepScheduler:
        """Build the scheduler for flow matching, where ``alpha = 1 - sigma``."""
        return cls(
            [1.0 - float(s) for s in sigmas],
            sigmas,
            order=order,
            solver_type=solver_type,
            lower_order_final=lower_order_final,
            disable_corrector=disable_corrector,
        )

    @property
    def num_steps(self) -> int:
        """Number of steps (and model calls) of the grid."""
        return len(self.sigmas) - 1

    @property
    def step_index(self) -> int:
        """Index of the node the next :meth:`step` starts from."""
        return self._step_index

    def reset(self) -> None:
        """Forget the history so the same grid can be sampled again."""
        self._step_index = 0
        self._history: list[mx.array] = []  # x0 predictions, newest first
        self._last_sample: mx.array | None = None
        self._last_order = 0

    def _combine(
        self, weights: tuple[float, list[float], float], x: mx.array, x0_t: mx.array | None
    ) -> mx.array:
        w_x, w_hist, w_t = weights
        acc = w_x * x.astype(mx.float32)
        for w, m in zip(w_hist, self._history):
            if w != 0.0:
                acc = acc + w * m.astype(mx.float32)
        if x0_t is not None:
            acc = acc + w_t * x0_t.astype(mx.float32)
        return acc

    def step(self, x0_pred: mx.array, sample: mx.array) -> mx.array:
        """Advance one node.

        Args:
            x0_pred: Prediction of the clean sample made on ``sample`` at the
                current node.
            sample: Current sample, as returned by the previous call.

        Returns:
            The sample at the next node, in the dtype of ``sample``.

        Raises:
            IndexError: When the grid is exhausted; call :meth:`reset`.
            ValueError: When the shapes differ.
        """
        i = self._step_index
        if i >= self.num_steps:
            raise IndexError(f"all {self.num_steps} steps are done; call reset() to sample again")
        if x0_pred.shape != sample.shape:
            raise ValueError(
                "x0_pred and sample must have the same shape, "
                f"got {x0_pred.shape} and {sample.shape}"
            )

        x = sample.astype(mx.float32)
        if self._last_sample is not None and (i - 1) not in self.disable_corrector:
            p = self._last_order
            weights = unipc_weights(
                self.alphas[i],
                self.sigmas[i],
                self.alphas[i - p : i][::-1],
                self.sigmas[i - p : i][::-1],
                corrector=True,
                solver_type=self.solver_type,
            )
            x = self._combine(weights, self._last_sample, x0_pred)

        self._history = [x0_pred, *self._history[: self.order - 1]]
        p = min(self.order, self.num_steps - i) if self.lower_order_final else self.order
        p = min(p, len(self._history))
        weights = unipc_weights(
            self.alphas[i + 1],
            self.sigmas[i + 1],
            self.alphas[i - p + 1 : i + 1][::-1],
            self.sigmas[i - p + 1 : i + 1][::-1],
            solver_type=self.solver_type,
        )
        out = self._combine(weights, x, None).astype(sample.dtype)
        self._last_sample, self._last_order = x, p
        self._step_index = i + 1
        return out

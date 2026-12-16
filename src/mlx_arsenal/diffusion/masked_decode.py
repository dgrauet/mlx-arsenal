"""Commit-step primitives for absorbing-mask diffusion LLMs (dLLMs).

Masked diffusion LLMs (LLaDA, Dream, LLaDA2.x, SDAR, Nemotron-Labs
Diffusion…) decode by repeatedly predicting every masked position and
committing ("transferring") a subset of the predictions. Every framework
(Fast-dLLM, dInfer, SGLang, LMDeploy) splits that step the same way:

1. per-position statistics of the logits (:func:`token_stats`);
2. a commit rule choosing which masked positions to fill
   (:func:`threshold_transfer`, :func:`topk_transfer`,
   :func:`factor_transfer`, :func:`entropy_bound_transfer`);
3. a per-step quota and a block schedule (:func:`transfer_schedule`,
   :func:`block_ranges`).

Revisions of committed tokens build on the same statistics: substitution
edits (:func:`edit_transfer`), DELETE / SPLIT edits (:func:`apply_block_edits`)
and CoDR confidence-drift remasking (:func:`token_prob`,
:func:`drift_probe_masks`, :func:`drift_remask`).

All functions are pure and batched per row (no batch averaging), and
compute in float32. The caller owns the model forward, the KV cache, the
mask / special token ids and the stopping logic. See
:func:`mlx_arsenal.attention.block_causal_mask` for block-causal models.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from .._permutation import invert_permutation_last_axis
from .._typing import item_int


class TokenStats(NamedTuple):
    """Per-position statistics of dLLM logits, as returned by :func:`token_stats`."""

    x0: mx.array
    """`(B, L)` int32 proposed token: argmax, or a Gumbel-max sample."""
    prob: mx.array
    """`(B, L)` float32 probability of `x0` under the temperature-1 softmax."""
    entropy: mx.array
    """`(B, L)` float32 entropy (nats) of the temperature-1 softmax."""


def _float32_logits(logits: mx.array, suppress_ids: Sequence[int]) -> tuple[mx.array, mx.array]:
    """Float32 `(B, L, V)` logits with `suppress_ids` at `-inf`, and their logsumexp.

    One float32 copy of the logits (at V ~ 262k, ~1 GiB per 1024 positions);
    probabilities are gathered from it, never a full softmax.
    """
    if logits.ndim != 3:
        raise ValueError(f"logits must have rank 3 (B, L, V), got shape {tuple(logits.shape)}")
    V = logits.shape[-1]
    ids = sorted(set(suppress_ids))
    if ids and (ids[0] < 0 or ids[-1] >= V):
        raise ValueError(f"suppress_ids must lie in [0, {V}), got {ids}")
    if len(ids) >= V:
        raise ValueError("suppress_ids must leave at least one token")
    lg = logits.astype(mx.float32)
    if ids:
        bias = mx.zeros((V,), dtype=mx.float32)
        bias[mx.array(ids)] = float("-inf")
        lg = lg + bias
    return lg, mx.logsumexp(lg, axis=-1, keepdims=True)


@mx.compile
def _gumbel_argmax(lg: mx.array, u: mx.array, inv_t: mx.array) -> mx.array:
    # argmax(l / T + Gumbel) samples softmax(l / T); u == 0 gives -inf noise.
    return mx.argmax(lg * inv_t - mx.log(-mx.log(u)), axis=-1)


@mx.compile
def _entropy(lg: mx.array, lse: mx.array) -> mx.array:
    logp = lg - lse
    p = mx.exp(logp)
    return -mx.sum(mx.where(p > 0, p * logp, 0.0), axis=-1)


def token_stats(
    logits: mx.array,
    *,
    temperature: float = 0.0,
    key: mx.array | None = None,
    suppress_ids: Sequence[int] = (),
) -> TokenStats:
    """Propose a token per position with its confidence and entropy.

    `x0` is the argmax of the logits when `temperature == 0`, otherwise a
    Gumbel-max sample of `softmax(logits / temperature)`, which is what the
    Fast-dLLM / LLaDA `add_gumbel_noise` + argmax computes. `prob` — the usual
    "low_confidence" score — and `entropy` always use the **un-noised,
    temperature-1** softmax, as in the reference implementations.

    Everything is computed in float32 (the reference code uses float64,
    which the MLX GPU lacks; near-ties may resolve differently). Entropy is
    NaN-safe for `-inf` logits.

    Args:
        logits: `(B, L, V)` logits, any float dtype.
        temperature: Sampling temperature, `>= 0`. `0` is greedy.
        key: PRNG key, required when `temperature > 0`; ignored otherwise.
        suppress_ids: Token ids never proposed (e.g. the mask token, or EOS
            before the end of the canvas). Their logits are set to `-inf`
            first, so `prob` and `entropy` are over the remaining vocabulary.
            Every position must keep at least one finite logit outside
            `suppress_ids`: for a position whose remaining logits are all
            `-inf` (e.g. a constrained vocabulary equal to the suppressed
            set), `x0` is undefined (argmax of a row of `-inf`, possibly a
            suppressed id) and `prob` is NaN. This is not checked, to avoid
            a host sync per decoding step.

    Returns:
        :class:`TokenStats` `(x0, prob, entropy)`, each `(B, L)`.
    """
    if not temperature >= 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if temperature > 0 and key is None:
        raise ValueError("key is required when temperature > 0")
    # The sampling noise and the entropy terms are fused by mx.compile.
    lg, lse = _float32_logits(logits, suppress_ids)

    if temperature > 0:
        u = mx.random.uniform(shape=lg.shape, key=key)
        x0 = _gumbel_argmax(lg, u, mx.array(1.0 / temperature, dtype=mx.float32))
    else:
        x0 = mx.argmax(lg, axis=-1)
    x0 = x0.astype(mx.int32)

    prob = mx.exp(mx.take_along_axis(lg, mx.expand_dims(x0, -1), axis=-1) - lse).squeeze(-1)
    entropy = _entropy(lg, lse)
    return TokenStats(x0=x0, prob=prob, entropy=entropy)


def _check_rule_inputs(scores: mx.array, candidates: mx.array, name: str) -> None:
    if scores.ndim != 2:
        raise ValueError(f"{name} must have rank 2 (B, L), got shape {tuple(scores.shape)}")
    if candidates.dtype != mx.bool_:
        raise ValueError(f"candidates must have bool dtype, got {candidates.dtype}")
    if tuple(candidates.shape) != tuple(scores.shape):
        raise ValueError(
            f"candidates shape {tuple(candidates.shape)} != {name} shape {tuple(scores.shape)}"
        )


def _rank(scores: mx.array, candidates: mx.array, *, descending: bool) -> mx.array:
    """Per-row rank of each candidate by score (0 = first); non-candidates rank last.

    Sorting is stable, so equal scores rank by position (lower first).
    Non-finite candidate scores are clamped to the finite range (NaN ranks
    last among candidates), so a non-candidate never outranks a candidate.
    """
    big = float(np.finfo(np.float32).max)
    key = scores.astype(mx.float32)
    if descending:
        key = -key
    key = mx.nan_to_num(key, nan=big, posinf=big, neginf=-big)
    key = mx.where(candidates, key, float("inf"))
    return invert_permutation_last_axis(mx.argsort(key, axis=-1))


def threshold_transfer(
    confidence: mx.array,
    candidates: mx.array,
    threshold: float,
    *,
    force_one: bool = True,
    strict: bool = False,
) -> mx.array:
    """Commit every candidate whose confidence reaches `threshold`.

    With `force_one`, a row that has candidates but none above the threshold
    commits exactly its most confident candidate (first position on ties),
    so decoding always progresses. This is Fast-dLLM's `get_transfer_index`
    with `threshold` (and SGLang's LowConfidence); dInfer instead lowers the
    threshold to `max - 1e-5`, which can commit several near-tied tokens.

    The comparison is `confidence >= threshold` (Fast-dLLM, Nemotron-Labs
    Diffusion); pass `strict=True` for `confidence > threshold`, which is what
    the LLaDA2.x reference `generate` uses.

    Args:
        confidence: `(B, L)` score, higher commits first (e.g.
            :attr:`TokenStats.prob`).
        candidates: `(B, L)` bool, positions that may be committed (masked,
            and inside the current block).
        threshold: Minimum confidence, in `[0, 1]`.
        force_one: Guarantee one commit per non-empty row.
        strict: Use `>` instead of `>=`.

    Returns:
        `(B, L)` bool, a subset of `candidates`.
    """
    _check_rule_inputs(confidence, candidates, "confidence")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    conf = confidence.astype(mx.float32)
    passes = conf > threshold if strict else conf >= threshold
    selected = mx.logical_and(candidates, passes)
    if not force_one:
        return selected
    top1 = mx.logical_and(candidates, _rank(confidence, candidates, descending=True) == 0)
    empty = mx.logical_not(mx.any(selected, axis=-1, keepdims=True))
    return mx.logical_or(selected, mx.logical_and(empty, top1))


def topk_transfer(confidence: mx.array, candidates: mx.array, k: int | mx.array) -> mx.array:
    """Commit the `k` most confident candidates of each row.

    Pair with :func:`transfer_schedule` for LLaDA-style fixed quotas
    (`k = schedule[:, step]`). Each row uses its own `k`; a `k` above the
    row's candidate count commits all of them.

    Args:
        confidence: `(B, L)` score, higher commits first.
        candidates: `(B, L)` bool, positions that may be committed.
        k: Non-negative int, or `(B,)` integer array of per-row counts. An
            array `k` is range-checked on the host (one sync per call),
            negligible next to the model forward it follows.

    Returns:
        `(B, L)` bool, a subset of `candidates`.
    """
    _check_rule_inputs(confidence, candidates, "confidence")
    B = confidence.shape[0]
    if isinstance(k, mx.array):
        if not mx.issubdtype(k.dtype, mx.integer) or tuple(k.shape) != (B,):
            raise ValueError(
                f"k must be an int or a ({B},) integer array, got {k.dtype} {tuple(k.shape)}"
            )
        if item_int(mx.min(k)) < 0:
            raise ValueError("k must be non-negative")
        kk = mx.expand_dims(k.astype(mx.int32), -1)
    else:
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")
        kk = mx.array(k, dtype=mx.int32)
    rank = _rank(confidence, candidates, descending=True)
    return mx.logical_and(candidates, rank < kk)


def _sorted_prefix(
    scores: mx.array, candidates: mx.array, admissible: mx.array, *, descending: bool
) -> mx.array:
    """Select the longest sorted prefix whose positions are all `admissible`.

    `admissible[:, i]` refers to the `i`-th candidate in sorted order;
    positions past the row's candidate count are ignored.
    """
    count = mx.sum(candidates, axis=-1, keepdims=True)
    in_range = mx.arange(scores.shape[-1]) < count
    passed = mx.logical_and(admissible, in_range).astype(mx.int32)
    n = mx.sum(mx.cumprod(passed, axis=-1), axis=-1, keepdims=True)
    rank = _rank(scores, candidates, descending=descending)
    return mx.logical_and(candidates, rank < n)


def factor_transfer(confidence: mx.array, candidates: mx.array, factor: float) -> mx.array:
    """Commit a confidence-dependent number of candidates (Fast-dLLM factor rule).

    Candidates are sorted by confidence (descending) and the longest prefix
    of length `n` is committed such that every `i <= n` satisfies
    `c_(i) >= 1 - factor / (i + 1)`, i.e. `(i + 1)(1 - c_(i)) <= factor`.
    The most confident candidate is always committed. This is Fast-dLLM's
    `get_transfer_index_dynamic`, except for its off-by-one: when only the
    last sorted candidate fails, the reference commits every candidate; this
    function does not.

    Args:
        confidence: `(B, L)` score in `[0, 1]`, higher commits first.
        candidates: `(B, L)` bool, positions that may be committed.
        factor: Parallelism factor, `> 0`; larger commits more per step.

    Returns:
        `(B, L)` bool, a subset of `candidates` with one or more commits per
        non-empty row.
    """
    _check_rule_inputs(confidence, candidates, "confidence")
    if not factor > 0:
        raise ValueError(f"factor must be > 0, got {factor}")
    filled = mx.where(candidates, confidence.astype(mx.float32), float("-inf"))
    sorted_conf = -mx.sort(-filled, axis=-1)
    i = mx.arange(1, confidence.shape[-1] + 1).astype(mx.float32)
    required = 1.0 - factor / (i + 1.0)
    admissible = mx.logical_or(sorted_conf >= required, i == 1)  # first always commits
    return _sorted_prefix(confidence, candidates, admissible, descending=True)


def entropy_bound_transfer(entropy: mx.array, candidates: mx.array, bound: float) -> mx.array:
    """Commit low-entropy candidates within a total entropy budget (EB-Sampler).

    Candidates are sorted by entropy (ascending) and the longest prefix is
    committed whose entropy, minus its largest term, stays within `bound`:
    `sum_{j < i} H_(j) <= bound` for every committed `i`. The lowest-entropy
    candidate is always committed. This is the EB-Sampler rule, also used by
    DiffusionGemma's `EntropyBoundSampler` to accept canvas tokens.

    Args:
        entropy: `(B, L)` non-negative per-position entropy (e.g.
            :attr:`TokenStats.entropy`), lower commits first.
        candidates: `(B, L)` bool, positions that may be committed.
        bound: Entropy budget `>= 0` (nats).

    Returns:
        `(B, L)` bool, a subset of `candidates` with one or more commits per
        non-empty row.
    """
    _check_rule_inputs(entropy, candidates, "entropy")
    if not bound >= 0:
        raise ValueError(f"bound must be >= 0, got {bound}")
    filled = mx.where(candidates, entropy.astype(mx.float32), 0.0)
    rank = _rank(entropy, candidates, descending=False)
    order = invert_permutation_last_axis(rank)  # rank's inverse is the sort order
    sorted_ent = mx.take_along_axis(filled, order, axis=-1)
    before = mx.cumsum(sorted_ent, axis=-1) - sorted_ent
    first = mx.arange(entropy.shape[-1]) == 0  # always commits, even with an inf entropy
    admissible = mx.logical_or(before <= bound, first)
    return _sorted_prefix(entropy, candidates, admissible, descending=False)


def _position_prefix(candidates: mx.array, admissible: mx.array) -> mx.array:
    """Select candidates, in position order, up to the first non-admissible one.

    Non-candidates neither break nor extend the prefix. The leftmost
    candidate of each row is always selected; when it is not admissible it
    is the only one.
    """
    first = mx.cumsum(candidates.astype(mx.int32), axis=-1) == 1
    passed = mx.logical_or(mx.logical_not(candidates), admissible)
    run = mx.cumprod(passed.astype(mx.int32), axis=-1) > 0
    return mx.logical_and(candidates, mx.logical_or(run, first))


def frontier_transfer(
    confidence: mx.array,
    candidates: mx.array,
    threshold: float,
    *,
    strict: bool = False,
) -> mx.array:
    """Commit the confident run that starts at the leftmost candidate.

    Candidates are visited in position order from the leftmost one (the
    frontier) and committed while their confidence reaches `threshold`; the
    first one that does not ends the run, and nothing ahead of it commits.
    When the leftmost candidate itself is below the threshold it is the only
    commit, so decoding always progresses.

    Compared with :func:`threshold_transfer`, this never commits a token
    ahead of text that is still masked, and its fallback is the frontier
    rather than the most confident position anywhere. Both differences
    matter when the window is wider than the block the model was trained
    with. It is the frontier-only rule with the frontier fallback of "Fast
    at the Frontier, Wrong at the Fallback" (Makarov et al., arXiv
    2611.20693).

    Args:
        confidence: `(B, L)` score, e.g. :attr:`TokenStats.prob`.
        candidates: `(B, L)` bool, positions that may be committed (masked,
            and inside the current window).
        threshold: Minimum confidence, in `[0, 1]`.
        strict: Use `>` instead of `>=`.

    Returns:
        `(B, L)` bool, a subset of `candidates` with one or more commits per
        non-empty row.
    """
    _check_rule_inputs(confidence, candidates, "confidence")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    conf = confidence.astype(mx.float32)
    passes = conf > threshold if strict else conf >= threshold
    return _position_prefix(candidates, passes)


def prefix_budget_transfer(cost: mx.array, candidates: mx.array, budget: float) -> mx.array:
    """Commit the leftmost candidates that fit a cumulative uncertainty budget.

    Candidates are visited in position order from the leftmost one and
    committed while the running sum of their costs, the current one
    included, stays within `budget`. The leftmost candidate always commits.
    Nothing commits past the first candidate that does not fit, and a NaN or
    infinite cost ends the prefix.

    With `cost = -log(prob)` the sum is the negative log of the joint
    probability of the committed span under the per-position marginals;
    :attr:`TokenStats.entropy` is the other usual cost. Both are in nats.
    This is the `PrefixBudget` rule proposed for SGLang (PR #55181). Unlike
    :func:`entropy_bound_transfer`, which sorts by entropy and may commit
    anywhere, the order here is the position.

    Args:
        cost: `(B, L)` non-negative per-position cost.
        candidates: `(B, L)` bool, positions that may be committed.
        budget: Finite budget `>= 0`, in the unit of `cost`.

    Returns:
        `(B, L)` bool, a subset of `candidates` with one or more commits per
        non-empty row.
    """
    _check_rule_inputs(cost, candidates, "cost")
    if not 0.0 <= budget < float("inf"):
        raise ValueError(f"budget must be finite and >= 0, got {budget}")
    spent = mx.cumsum(mx.where(candidates, cost.astype(mx.float32), 0.0), axis=-1)
    return _position_prefix(candidates, spent <= budget)


def transfer_schedule(num_masked: mx.array, steps: int) -> mx.array:
    """Per-step commit quota spreading each row's masked count over `steps`.

    Row `b` commits `n_b // steps` tokens per step, plus one on its first
    `n_b % steps` steps, so the quotas sum to `n_b`. This is LLaDA /
    Fast-dLLM's `get_num_transfer_tokens` (the linear-schedule expectation),
    computed per row. Use with :func:`topk_transfer`:
    `topk_transfer(conf, candidates, schedule[:, step])`.

    Args:
        num_masked: `(B,)` non-negative integer count of masked positions per
            row (typically in the current block). Range-checked on the host
            (one sync per call).
        steps: Number of denoising steps, `>= 1`.

    Returns:
        `(B, steps)` int32 quotas.
    """
    if num_masked.ndim != 1:
        raise ValueError(f"num_masked must be 1D, got shape {tuple(num_masked.shape)}")
    if not mx.issubdtype(num_masked.dtype, mx.integer):
        raise ValueError(f"num_masked must have an integer dtype, got {num_masked.dtype}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if num_masked.size and item_int(mx.min(num_masked)) < 0:
        raise ValueError("num_masked must be non-negative")
    n = mx.expand_dims(num_masked.astype(mx.int32), -1)
    base = mx.floor_divide(n, steps)
    extra = mx.arange(steps) < (n - base * steps)
    return (base + extra.astype(mx.int32)).astype(mx.int32)


def block_ranges(
    prompt_len: int, gen_len: int, block_len: int, *, align: bool = False
) -> list[tuple[int, int]]:
    """Half-open `(start, end)` blocks covering the generation span.

    The span is `[prompt_len, prompt_len + gen_len)`. With `align=False`
    blocks start at `prompt_len` (LLaDA 1.x, Dream, Fast-dLLM). With
    `align=True` block boundaries sit on absolute multiples of `block_len`,
    so the first block may be partial (dInfer `start_block_align`); use this
    for block-causal models, whose blocks match
    :func:`~mlx_arsenal.attention.block_causal_mask`. The last block is
    truncated when the span is not a multiple of `block_len`.

    Args:
        prompt_len: Prompt length, `>= 0`.
        gen_len: Number of tokens to generate, `>= 1`.
        block_len: Block size, `>= 1`.
        align: Align block boundaries on absolute positions.

    Returns:
        List of `(start, end)` index pairs, in order.
    """
    if prompt_len < 0:
        raise ValueError(f"prompt_len must be >= 0, got {prompt_len}")
    if gen_len < 1:
        raise ValueError(f"gen_len must be >= 1, got {gen_len}")
    if block_len < 1:
        raise ValueError(f"block_len must be >= 1, got {block_len}")
    end = prompt_len + gen_len
    first = (prompt_len // block_len + 1) * block_len if align else prompt_len + block_len
    bounds = [prompt_len, *range(first, end, block_len), end]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:])]


def edit_transfer(
    x0: mx.array,
    prob: mx.array,
    tokens: mx.array,
    editable: mx.array,
    threshold: float,
    *,
    strict: bool = True,
) -> mx.array:
    """Revise committed tokens the model now confidently predicts differently.

    Token-to-token (T2T) editing, as in LLaDA2.1/2.2 (``editing_threshold``),
    Nemotron-Labs Diffusion and SGLang's JointThreshold: an editable position
    is overwritten with ``x0`` when ``x0`` differs from the current token and
    its confidence exceeds ``threshold``. No edit is forced — a step may edit
    nothing. Apply it alongside a mask-commit rule:
    ``tokens = mx.where(commit | edit, x0, tokens)``.

    Which positions are editable (committed and outside the prompt in the
    LLaDA2.1 reference; mlx-vlm additionally stops at the first EOS when
    ``eos_early_stop`` is on) and when to stop iterating are caller-side; see
    the LLaDA2.1 loop in the dLLM research note. ``x0`` may be the mask token if
    it is not suppressed in :func:`token_stats`.

    Args:
        x0: `(B, L)` integer proposed tokens (:attr:`TokenStats.x0`).
        prob: `(B, L)` confidence of `x0` (:attr:`TokenStats.prob`).
        tokens: `(B, L)` integer current tokens.
        editable: `(B, L)` bool, positions that may be revised.
        threshold: Minimum confidence, in `[0, 1]`.
        strict: Compare with `>` (LLaDA2.1 reference, default) or `>=`.

    Returns:
        `(B, L)` bool, a subset of ``editable & (x0 != tokens)``.
    """
    if x0.ndim != 2:
        raise ValueError(f"x0 must have rank 2 (B, L), got shape {tuple(x0.shape)}")
    shapes = {tuple(a.shape) for a in (x0, prob, tokens, editable)}
    if len(shapes) != 1:
        raise ValueError(
            f"x0, prob, tokens and editable must share one shape, got {sorted(shapes)}"
        )
    if editable.dtype != mx.bool_:
        raise ValueError(f"editable must have bool dtype, got {editable.dtype}")
    if not mx.issubdtype(x0.dtype, mx.integer) or not mx.issubdtype(tokens.dtype, mx.integer):
        raise ValueError(
            f"x0 and tokens must have integer dtypes, got {x0.dtype} and {tokens.dtype}"
        )
    if not mx.issubdtype(prob.dtype, mx.floating):
        raise ValueError(f"prob must have a floating dtype, got {prob.dtype}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    p = prob.astype(mx.float32)
    confident = p > threshold if strict else p >= threshold
    changed = mx.not_equal(x0.astype(mx.int64), tokens.astype(mx.int64))
    return mx.logical_and(mx.logical_and(editable, changed), confident)


def token_prob(logits: mx.array, tokens: mx.array, *, suppress_ids: Sequence[int] = ()) -> mx.array:
    """Probability of given tokens under the temperature-1 softmax of the logits.

    The counterpart of :attr:`TokenStats.prob` for tokens that are not the
    argmax, e.g. how confident a probe forward still is in tokens committed
    earlier (:func:`drift_remask`). Pass the same ``suppress_ids`` as to
    :func:`token_stats` so the two probabilities are comparable. A token in
    ``suppress_ids`` gets probability ``0``. Token ids are not range-checked,
    to avoid a host sync per step.

    Args:
        logits: `(B, L, V)` logits, any float dtype.
        tokens: `(B, L)` integer token ids in `[0, V)`.
        suppress_ids: Token ids removed from the softmax, as in
            :func:`token_stats`.

    Returns:
        `(B, L)` float32 probabilities.
    """
    lg, lse = _float32_logits(logits, suppress_ids)
    if tuple(tokens.shape) != tuple(logits.shape[:2]):
        raise ValueError(
            f"tokens must have shape {tuple(logits.shape[:2])}, got {tuple(tokens.shape)}"
        )
    if not mx.issubdtype(tokens.dtype, mx.integer):
        raise ValueError(f"tokens must have an integer dtype, got {tokens.dtype}")
    idx = mx.expand_dims(tokens.astype(mx.int32), -1)
    return mx.exp(mx.take_along_axis(lg, idx, axis=-1) - lse).squeeze(-1)


def drift_probe_masks(start: int, length: int, num_partitions: int = 2) -> mx.array:
    """Positions each CoDR probe forward masks: one stride class of the generation each.

    CoDR (Confidence-Drift Remasking) re-scores committed tokens by masking a
    stride-``k`` residue class of the generated span and reading the model's
    confidence in the original tokens there (:func:`token_prob`). Probe ``i``
    masks every position ``p >= start`` with ``(p - start) % k == i``; the
    ``k`` probes cover the generated span exactly once and never touch the
    prompt. Each probe is one extra forward.

    Args:
        start: First generated position (the prompt length), ``>= 0``.
        length: Canvas length, ``>= start``.
        num_partitions: Number of probes ``k``, ``>= 2`` (CoDR default 2).

    Returns:
        `(k, length)` bool masks; row ``i`` broadcasts against `(B, length)`.
    """
    if start < 0 or length < start:
        raise ValueError(f"need 0 <= start <= length, got start={start}, length={length}")
    if num_partitions < 2:
        raise ValueError(f"num_partitions must be >= 2, got {num_partitions}")
    offset = mx.arange(length) - start
    classes = mx.arange(num_partitions)[:, None]
    return mx.logical_and(
        mx.greater_equal(offset, 0), mx.equal(mx.remainder(offset, num_partitions), classes)
    )


def drift_remask(
    commit_prob: mx.array,
    probe_prob: mx.array,
    eligible: mx.array,
    threshold: float = 0.0,
) -> mx.array:
    """Committed tokens whose confidence dropped since they were committed (CoDR).

    CoDR (arXiv 2610.08833) remasks a token when the confidence it had at
    commit time exceeds its confidence under the current context by more
    than ``threshold``: ``commit_prob - probe_prob > threshold``. The paper's
    default ``threshold = 0`` (ablated up to 0.30) remasks any drop. The
    caller then refills the remasked positions with its commit rule, and
    records the refill confidences as the new ``commit_prob``.

    Args:
        commit_prob: `(B, L)` confidence of each token when it was committed
            (:attr:`TokenStats.prob` at that step).
        probe_prob: `(B, L)` confidence of the same tokens under the probe
            forwards (:func:`token_prob` with :func:`drift_probe_masks`).
        eligible: `(B, L)` bool, positions that may be remasked (committed
            generated tokens; CoDR: every generated position before the end
            of the finished block).
        threshold: Allowed drop; finite.

    Returns:
        `(B, L)` bool, a subset of ``eligible``.
    """
    shapes = {tuple(a.shape) for a in (commit_prob, probe_prob, eligible)}
    if len(shapes) != 1:
        raise ValueError(
            f"commit_prob, probe_prob and eligible must share one shape, got {sorted(shapes)}"
        )
    if eligible.dtype != mx.bool_:
        raise ValueError(f"eligible must have bool dtype, got {eligible.dtype}")
    for name, a in (("commit_prob", commit_prob), ("probe_prob", probe_prob)):
        if not mx.issubdtype(a.dtype, mx.floating):
            raise ValueError(f"{name} must have a floating dtype, got {a.dtype}")
    if not math.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold}")
    drop = commit_prob.astype(mx.float32) - probe_prob.astype(mx.float32)
    return mx.logical_and(eligible, drop > threshold)


def apply_block_edits(
    old: mx.array,
    new: mx.array,
    is_orig_mask: mx.array,
    *,
    prompt_len: int | mx.array,
    mask_id: int,
    delete_id: int,
    split_id: int,
) -> tuple[mx.array, mx.array]:
    """Consume DELETE / SPLIT edit tokens in a fixed-length block (LLaDA2.2 InDel).

    LLaDA2.2 can write two structural tokens into a block. DELETE removes its
    position, so the rest of the block shifts left. SPLIT expands its position
    into ``[mask_id, old_token]``, inserting a new mask before the token it
    replaced. The block keeps its length: the result is truncated or padded on
    the right with masks. ``is_orig_mask`` follows each token, and every mask
    this creates (SPLIT or padding) is marked non-original.

    This is SGLang's ``JointThresholdInDel._apply_edit_operations`` (PR
    #31773), vectorized. The rest of the step composes from existing rules:

    * M2T, while original masks remain: with ``k = 1 + (#masks -
      #original masks)``, take ``threshold_transfer(prob, masks, t,
      strict=True, force_one=False)`` if it selects at least ``k`` positions,
      else ``topk_transfer(prob, masks, k)``. At least one original mask is then
      resolved per step. Before ranking, re-argmax original masks whose
      argmax is ``mask_id`` with that logit set to ``-inf``.
    * T2T: :func:`edit_transfer` on committed suffix positions.
    * ``new = mx.where(m2t | t2t, x0, old)``, then this function.
    * Final cleanup: forbid ``mask_id``, ``delete_id`` and ``split_id`` in the
      logits and commit every remaining mask.

    The post-edit budget and the anti-loop memory are caller-side state.

    Args:
        old: `(B, L)` integer block before this step's writes. SPLIT keeps
            ``old`` at its position; the prompt prefix is copied from it.
        new: `(B, L)` integer block after this step's writes (same dtype as
            ``old``). Only suffix positions are interpreted as edits.
        is_orig_mask: `(B, L)` bool, masks present when the block started (as
            opposed to masks introduced by edits).
        prompt_len: Length of the prompt prefix in the block, an int (numpy
            integers included) or a `(B,)` integer array.
        mask_id: Mask token id.
        delete_id: DELETE token id.
        split_id: SPLIT (insert) token id.

    Returns:
        ``(tokens, is_orig_mask)``, both `(B, L)`, with the dtypes of ``old``
        and ``is_orig_mask``.
    """
    if old.ndim != 2 or tuple(old.shape) != tuple(new.shape):
        raise ValueError(
            f"old and new must share one (B, L) shape, got {tuple(old.shape)} and "
            f"{tuple(new.shape)}"
        )
    if tuple(is_orig_mask.shape) != tuple(old.shape):
        raise ValueError(
            f"is_orig_mask shape {tuple(is_orig_mask.shape)} != block shape {tuple(old.shape)}"
        )
    if is_orig_mask.dtype != mx.bool_:
        raise ValueError(f"is_orig_mask must have bool dtype, got {is_orig_mask.dtype}")
    B, L = old.shape
    if isinstance(prompt_len, mx.array):
        if not mx.issubdtype(prompt_len.dtype, mx.integer) or prompt_len.size not in (1, B):
            raise ValueError(
                f"prompt_len must be an int or a (B,) integer array, got shape "
                f"{tuple(prompt_len.shape)} and dtype {prompt_len.dtype}"
            )
        plen = prompt_len.reshape(-1, 1)
    else:
        plen = operator.index(prompt_len)
    suffix = mx.arange(L)[None, :] >= plen
    new = new.astype(old.dtype)
    is_delete = mx.logical_and(suffix, new == delete_id)
    is_split = mx.logical_and(suffix, new == split_id)

    # Each position emits 0 (DELETE), 2 (SPLIT: mask + old token) or 1 token.
    # The position's own token lands on the last slot it emits; a SPLIT's mask
    # needs no scatter because the output starts filled with masks.
    width = mx.where(is_delete, 0, mx.where(is_split, 2, 1))
    dest = mx.cumsum(width, axis=1) - 1
    overflow = 2 * L  # deleted positions write into a discarded slot
    dest = mx.where(is_delete, overflow, dest).astype(mx.int32)
    token = mx.where(mx.logical_or(is_split, mx.logical_not(suffix)), old, new)

    # Scatter in int32: the GPU scatter has no 64-bit kernel, and tokenizer
    # ids often arrive as int64 from numpy.
    out_tokens = mx.full((B, overflow + 1), mask_id, dtype=mx.int32)
    out_tokens = mx.put_along_axis(out_tokens, dest, token.astype(mx.int32), axis=1)
    out_orig = mx.zeros((B, overflow + 1), dtype=mx.bool_)
    out_orig = mx.put_along_axis(out_orig, dest, is_orig_mask, axis=1)
    return out_tokens[:, :L].astype(old.dtype), out_orig[:, :L]

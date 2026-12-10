"""Content-dependent block-sparse attention masks (XAttention-style).

The shipped video masks are static patterns. Dynamic predictors instead
score every (query block, key block) pair from the actual Q/K and keep the
blocks carrying most of the attention mass. This module implements the
XAttention estimator (Xu et al., arXiv 2503.16428) as dense MLX array math,
written from the paper's description:

1. :func:`antidiagonal_block_scores` — cheap per-block attention mass
   estimate from strided anti-diagonal sums (~1/stride of ``QKᵀ`` FLOPs).
2. :func:`top_p_block_mask` — per query block, keep the smallest set of key
   blocks covering a fraction ``τ`` of the mass; ``τ`` may be per head.

SPADE (Liu et al., arXiv 2608.03335) adds input-adaptive blocking:
:func:`block_self_similarity` (query cohesion per block),
:func:`select_tiling` (per-head choice among candidate 3D tilings),
:func:`minmax_block_scores` (min/max block summaries) and
:func:`top_k_block_mask` (fixed per-row budget).

The masks are block-level and additive, consumable as ``block_mask`` by
:func:`~mlx_arsenal.attention.centroid_compensated_attention` with
``labels = mx.arange(N) // block_size``. For reuse across denoising steps
see :class:`mlx_arsenal.diffusion.HeadMaskCache`.

RBS-Attention (Song et al., arXiv 2609.20971) guards centroid estimates
against mean dilution: :func:`radius_bounded_block_scores` (centroid and
radius-bounded log scores) and :func:`relative_block_mask` (keep blocks
within ``α`` of the row maximum).

Sol-Attn (arXiv 2607.24027) routes from block centroids alone:
:func:`centroid_threshold_block_mask` keeps the key blocks whose centroid
score clears a per-row ``mean + τ·std`` threshold, plus a diagonal band.

TriTile (arXiv 2610.35706, titled Triage in its v1) ranks blocks by the error
of skipping them rather than by mass: :func:`skip_error_block_scores` predicts, from block moments,
how much replacing a key block by its centroid changes the output.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import mlx.core as mx

from mlx_arsenal._permutation import invert_permutation_last_axis
from mlx_arsenal.attention.compensation import tile_labels


def antidiagonal_block_scores(
    q: mx.array,
    k: mx.array,
    *,
    block_size: int = 128,
    stride: int = 16,
    scale: float | None = None,
) -> mx.array:
    """Estimate the attention mass of every (query block, key block) pair.

    Tokens are grouped into contiguous blocks of ``block_size``. Each
    ``stride × stride`` sub-block of ``QKᵀ`` is summarized by the sum along
    its anti-diagonal, ``Σ_r q_{iS+S-1-r} · k_{jS+r}``, which touches every
    query and key of the sub-block once. These strided logits (scaled by
    ``scale / stride``) are softmaxed per row in float32, summed over each
    ``(block_size/stride)²`` tile, and normalized so every query-block row
    sums to 1. XAttention keeps the raw tile sums; the normalization does not
    change :func:`top_p_block_mask`, which is relative to the row total.

    The strided matmul costs about ``1/stride`` of a full ``QKᵀ`` in FLOPs;
    the logits and softmax are ``1/stride²`` of the full attention matrix.
    All ``B·H`` heads are scored at once: transient memory is roughly
    ``2 · B·H · (Nq/stride)·(Nk/stride) · 4`` bytes (logits + softmax) —
    ≈16 MB per head at ``N = 32k``, ``stride = 16``, but ≈14 GB for a Wan
    720p layer (``N ≈ 75.8k``, ``H = 40``, CFG ``B = 2``). For large models,
    call it per head slice (``q[:, h0:h1]``) and concatenate.

    Sequence lengths must be multiples of ``block_size``: pad beforehand.
    Zero-padded keys still take softmax mass (as in XAttention's non-causal
    mode); mask their blocks out afterwards if that matters. Permute tokens
    first (e.g. :func:`~mlx_arsenal.attention.block_contiguous_permutation`)
    if blocks should follow another order.

    Args:
        q: ``(B, H, Nq, D)`` queries, ``Nq`` a multiple of ``block_size``.
        k: ``(B, H, Nk, D)`` keys with the same ``(B, H)`` (GQA not
            supported), ``Nk`` a multiple of ``block_size``.
        block_size: Block size in tokens, a multiple of ``stride``.
        stride: Anti-diagonal sampling stride, ``>= 1``.
        scale: Logit scale. Defaults to ``1 / sqrt(D)``.

    Returns:
        ``(B, H, Nq // block_size, Nk // block_size)`` float32 block masses,
        each row summing to 1.
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"q and k must have rank 4, got {q.ndim} and {k.ndim}")
    if k.shape[:2] != q.shape[:2]:
        raise ValueError(f"q and k must share (batch, heads), got {q.shape[:2]} and {k.shape[:2]}")
    B, H, Nq, D = q.shape
    Nk = k.shape[2]
    if k.shape[3] != D:
        raise ValueError(f"q and k head dim differ: {D} vs {k.shape[3]}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if block_size % stride:
        raise ValueError(f"block_size ({block_size}) must be a multiple of stride ({stride})")
    if Nq % block_size or Nk % block_size:
        raise ValueError(f"Nq ({Nq}) and Nk ({Nk}) must be a multiple of block_size ({block_size})")

    S = stride
    s = 1.0 / math.sqrt(D) if scale is None else scale
    # Slot r of a strided row holds k_{jS+r} and q_{iS+S-1-r}: their dot
    # products summed over r give the anti-diagonal of each S×S sub-block.
    k_r = k.astype(mx.float32).reshape(B, H, Nk // S, S * D)
    q_r = (
        q.astype(mx.float32)
        .reshape(B, H, Nq // S, S, D)[:, :, :, ::-1, :]
        .reshape(B, H, Nq // S, S * D)
    )
    probs = mx.softmax((q_r @ k_r.swapaxes(-1, -2)) * (s / S), axis=-1)
    t = block_size // S
    tiles = probs.reshape(B, H, Nq // block_size, t, Nk // block_size, t).sum(axis=(3, 5))
    return tiles / t


def top_p_block_mask(scores: mx.array, threshold: float | mx.array) -> mx.array:
    """Keep, per query block, the key blocks covering a fraction ``τ`` of the mass.

    Key blocks are ranked by score (descending, stable: lower index first on
    ties) and a block is kept while the mass ranked *before* it is below
    ``τ · row_total`` — so the block crossing the threshold is kept, and every
    row keeps at least one block (also when a row is all zeros). This is
    XAttention's non-causal selection rule, except that XAttention's scatter
    also re-marks key block 0 in every row as a side effect; this function
    keeps only the top-p set.

    ``threshold`` may be one value per head, e.g. the per-head table produced
    by an offline calibration such as HEART's EBC.

    Scores must be finite: a NaN makes its row total NaN, and only the forced
    top-ranked block survives. Validating a ``threshold`` array reads it on
    the host (one sync per call), negligible next to the attention it gates.

    Args:
        scores: ``(B, H, Cq, Ck)`` non-negative block scores, e.g. from
            :func:`antidiagonal_block_scores`.
        threshold: ``τ`` in ``(0, 1]``, or an ``(H,)`` array of per-head
            values in ``(0, 1]``.

    Returns:
        ``(B, H, Cq, Ck)`` float32 additive mask: ``0`` for kept blocks,
        ``-inf`` for skipped ones. For token-level attention without
        compensation, expand it with ``mx.repeat`` along the last two axes
        by ``block_size``.
    """
    if scores.ndim != 4:
        raise ValueError(f"scores must have rank 4 (B, H, Cq, Ck), got shape {tuple(scores.shape)}")
    H = scores.shape[1]
    if isinstance(threshold, mx.array):
        if tuple(threshold.shape) != (H,):
            raise ValueError(
                f"threshold array must have shape ({H},), got {tuple(threshold.shape)}"
            )
        tau = threshold.astype(mx.float32)
        if not mx.all(mx.logical_and(tau > 0, tau <= 1)).item():
            raise ValueError("threshold values must be in (0, 1]")
        tau = tau.reshape(1, H, 1, 1)
    else:
        if not 0 < threshold <= 1:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        tau = mx.array(threshold, dtype=mx.float32)

    s = scores.astype(mx.float32)
    order = mx.argsort(-s, axis=-1)
    ranked = mx.take_along_axis(s, order, axis=-1)
    before = mx.cumsum(ranked, axis=-1) - ranked
    total = mx.sum(s, axis=-1, keepdims=True)
    keep_ranked = mx.logical_or(before < tau * total, mx.arange(s.shape[-1]) == 0)
    keep = mx.put_along_axis(mx.zeros(s.shape, dtype=mx.bool_), order, keep_ranked, axis=-1)
    return mx.where(keep, 0.0, float("-inf")).astype(mx.float32)


_ZERO_NORM = 1e-8


def block_self_similarity(x: mx.array, *, block_size: int) -> mx.array:
    """Mean pairwise cosine similarity of the tokens inside each contiguous block.

    SPADE's query-cohesion summary (arXiv 2608.03335, "SICS"): for each block
    of ``block_size`` consecutive tokens, the mean cosine similarity over all
    pairs of distinct tokens, ignoring zero-norm (padding) tokens. Computed
    in ``O(block_size · D)`` as ``(‖Σ x̂‖² − Σ‖x̂‖²) / (n(n−1))`` with ``x̂`` the
    normalized valid tokens and ``n`` their count; blocks with fewer than two
    valid tokens score 0. High values mean the block's queries point the same
    way, so a per-block summary (e.g. :func:`minmax_block_scores`) represents
    them well.

    Args:
        x: ``(B, H, N, D)`` tokens (typically queries) in block order.
        block_size: Tokens per block; ``N`` must be a multiple.

    Returns:
        ``(B, H, N // block_size)`` float32 in ``[-1, 1]``.
    """
    if x.ndim != 4:
        raise ValueError(f"x must have rank 4 (B, H, N, D), got shape {tuple(x.shape)}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    B, H, N, D = x.shape
    if N % block_size:
        raise ValueError(f"N ({N}) must be a multiple of block_size ({block_size})")
    xb = x.astype(mx.float32).reshape(B, H, N // block_size, block_size, D)
    norm = mx.linalg.norm(xb, axis=-1, keepdims=True)
    valid = norm > _ZERO_NORM
    unit = mx.where(valid, xb / mx.maximum(norm, _ZERO_NORM), 0.0)
    total = mx.sum(mx.square(mx.sum(unit, axis=-2)), axis=-1)
    self_terms = mx.sum(mx.square(unit), axis=(-1, -2))
    n = mx.sum(valid.astype(mx.float32), axis=(-1, -2))
    pairs = n * (n - 1)
    return mx.where(pairs > 0, (total - self_terms) / mx.maximum(pairs, 1.0), 0.0)


def select_tiling(
    q: mx.array,
    grid: tuple[int, int, int],
    tiles: Sequence[tuple[int, int, int]],
) -> mx.array:
    """Pick, per head, the 3D tiling under which the queries are most cohesive.

    SPADE's input-adaptive blocking: for each candidate ``(tt, th, tw)`` tile,
    tokens (T-major, ``N = T·H·W``) are reordered so every tile is contiguous
    and the tiles' :func:`block_self_similarity` is averaged. Each (batch,
    head) takes the candidate with the highest mean cohesion (the first one
    on ties). To use a choice, reorder q/k/v with
    ``mx.argsort(tile_labels(T, H, W, tile=tiles[c]))`` along the token axis
    and build block masks with ``block_size = tt·th·tw``.

    Args:
        q: ``(B, H, N, D)`` queries in T-major token order.
        grid: ``(T, H, W)`` latent grid with ``T·H·W == N``.
        tiles: Candidate tile shapes, each dividing ``grid``.

    Returns:
        ``(B, H)`` int32 index into ``tiles``.
    """
    if q.ndim != 4:
        raise ValueError(f"q must have rank 4 (B, H, N, D), got shape {tuple(q.shape)}")
    T, Hg, W = grid
    if T * Hg * W != q.shape[2]:
        raise ValueError(f"grid {grid} has {T * Hg * W} tokens, q has {q.shape[2]}")
    if not tiles:
        raise ValueError("tiles must list at least one candidate")
    cohesion = []
    for tile in tiles:
        order = mx.argsort(tile_labels(T, Hg, W, tile=tile))
        blocked = mx.take(q, order, axis=2)
        size = tile[0] * tile[1] * tile[2]
        cohesion.append(mx.mean(block_self_similarity(blocked, block_size=size), axis=-1))
    return mx.argmax(mx.stack(cohesion), axis=0).astype(mx.int32)


def minmax_block_scores(q: mx.array, k: mx.array, *, block_size: int) -> mx.array:
    """Cheap per-block attention estimate from element-wise min/max summaries.

    SPADE's estimator ("DSA"): each block of ``block_size`` consecutive
    tokens is summarized by its element-wise max and min over tokens, and the
    (query block, key block) score is
    ``max((q_max + q_min) · k_maxᵀ, (q_max + q_min) · k_minᵀ)`` — a
    ``(Nq/bs) × (Nk/bs)`` matmul pair instead of ``Nq × Nk``. Scores are
    unscaled logit estimates (as in the reference): rank them with
    :func:`top_k_block_mask`, or softmax each row before
    :func:`top_p_block_mask`. Reorder tokens first (e.g. by the tiling from
    :func:`select_tiling`) so blocks are meaningful.

    Args:
        q: ``(B, H, Nq, D)`` queries in block order.
        k: ``(B, H, Nk, D)`` keys in block order, same ``(B, H)``.
        block_size: Tokens per block; ``Nq`` and ``Nk`` must be multiples.

    Returns:
        ``(B, H, Nq // block_size, Nk // block_size)`` float32 scores.
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"q and k must have rank 4, got {q.ndim} and {k.ndim}")
    if k.shape[:2] != q.shape[:2]:
        raise ValueError(f"q and k must share (batch, heads), got {q.shape[:2]} and {k.shape[:2]}")
    B, H, Nq, D = q.shape
    Nk = k.shape[2]
    if k.shape[3] != D:
        raise ValueError(f"q and k head dim differ: {D} vs {k.shape[3]}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if Nq % block_size or Nk % block_size:
        raise ValueError(f"Nq ({Nq}) and Nk ({Nk}) must be a multiple of block_size ({block_size})")
    qb = q.astype(mx.float32).reshape(B, H, Nq // block_size, block_size, D)
    kb = k.astype(mx.float32).reshape(B, H, Nk // block_size, block_size, D)
    q_mid = mx.max(qb, axis=3) + mx.min(qb, axis=3)
    with_max = q_mid @ mx.max(kb, axis=3).swapaxes(-1, -2)
    with_min = q_mid @ mx.min(kb, axis=3).swapaxes(-1, -2)
    return mx.maximum(with_max, with_min)


def top_k_block_mask(scores: mx.array, k: int) -> mx.array:
    """Keep the ``k`` highest-scoring key blocks of every query-block row.

    SPADE's selection rule (a fixed block budget, e.g. 17 % of the key
    blocks on Wan 2.1). Ties keep the lower block index; ``k`` larger than
    the number of key blocks keeps them all.

    Args:
        scores: ``(B, H, Cq, Ck)`` block scores, e.g. from
            :func:`minmax_block_scores` or :func:`antidiagonal_block_scores`.
        k: Blocks kept per row, ``>= 1``.

    Returns:
        ``(B, H, Cq, Ck)`` float32 additive mask (``0`` kept, ``-inf`` skipped).
    """
    if scores.ndim != 4:
        raise ValueError(f"scores must have rank 4 (B, H, Cq, Ck), got shape {tuple(scores.shape)}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    rank = invert_permutation_last_axis(mx.argsort(-scores.astype(mx.float32), axis=-1))
    return mx.where(rank < k, 0.0, float("-inf")).astype(mx.float32)


def _quantile(x: mx.array, p: float) -> mx.array:
    """Linear-interpolated quantile ``p`` along the last axis (numpy's default)."""
    n = x.shape[-1]
    s = mx.sort(x, axis=-1)
    pos = p * (n - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return s[..., lo] * (1.0 - frac) + s[..., hi] * frac


def radius_bounded_block_scores(
    q: mx.array,
    k: mx.array,
    *,
    block_size: int,
    low: float = 0.5,
    high: float = 0.9,
) -> tuple[mx.array, mx.array]:
    """RBS-Attention block scores: centroid and radius-bounded ("rescue").

    A block centroid ``c_b`` can hide one strongly matching key among keys that
    cancel it ("mean dilution"). RBS (arXiv 2609.20971) adds the key block's
    radius ``r_b = max ‖k − c_b‖₂``: by Cauchy-Schwarz
    ``qᵀk ≤ qᵀc_b + ‖q‖·r_b`` for every key of the block. Per query token::

        ℓ_base   = qᵀc_b / √D
        ℓ_rescue = (qᵀc_b + ‖q‖·r_b·β_b) / √D

    with ``β_b = clip((r_b − r_low) / (r_high − r_low), 0, 1)`` from the
    ``low`` / ``high`` quantiles of the radii of each (batch, head), so only
    unusually spread blocks get the bound. Each (query block, key block) score
    is the logsumexp of the logits over the query block's tokens — the log of
    the paper's ``Σ exp(ℓ)``. Select with :func:`relative_block_mask` per
    branch and take the union (``mx.maximum`` of the additive masks), plus any
    forced blocks (sinks, diagonal band).

    ``β_b`` is 1 above ``r_high`` and 0 below ``r_low``; when the two
    quantiles coincide it is ``1`` for blocks strictly wider than ``r_low``.

    Unlike the other estimators it scores every query token: an
    ``Nq × Nk / block_size`` matmul, cheaper than ``QKᵀ`` by ``block_size``
    in FLOPs, but it holds about three ``(B, H, Nq, Nk / block_size)``
    float32 tensors at once — ≈1.1 GB per head for a Wan 720p layer
    (``N ≈ 75.8k``, ``block_size = 64``). Call it per head (or per group of
    heads) at video scale.

    Args:
        q: ``(B, H, Nq, D)`` queries in block order.
        k: ``(B, H, Nk, D)`` keys in block order, same ``(B, H)``.
        block_size: Tokens per block; ``Nq`` and ``Nk`` must be multiples.
        low: Radius quantile below which ``β_b = 0`` (paper: 0.5).
        high: Radius quantile above which ``β_b = 1`` (paper: 0.9).

    Returns:
        ``(base, rescue)``, each ``(B, H, Nq // block_size, Nk // block_size)``
        float32 **log** scores. Use them with :func:`relative_block_mask` or
        :func:`top_k_block_mask` (order-only); :func:`top_p_block_mask` needs
        masses, i.e. ``mx.softmax(scores, axis=-1)`` first.
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"q and k must have rank 4, got {q.ndim} and {k.ndim}")
    if k.shape[:2] != q.shape[:2]:
        raise ValueError(f"q and k must share (batch, heads), got {q.shape[:2]} and {k.shape[:2]}")
    B, H, Nq, D = q.shape
    Nk = k.shape[2]
    if k.shape[3] != D:
        raise ValueError(f"q and k head dim differ: {D} vs {k.shape[3]}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if Nq % block_size or Nk % block_size:
        raise ValueError(f"Nq ({Nq}) and Nk ({Nk}) must be a multiple of block_size ({block_size})")
    if not 0.0 <= low < high <= 1.0:
        raise ValueError(f"need 0 <= low < high <= 1, got low={low}, high={high}")
    kb = k.astype(mx.float32).reshape(B, H, Nk // block_size, block_size, D)
    centroid = mx.mean(kb, axis=3)  # (B, H, Ck, D)
    radius = mx.max(mx.linalg.norm(kb - centroid[:, :, :, None], axis=-1), axis=-1)  # (B, H, Ck)
    r_low = _quantile(radius, low)[..., None]
    r_high = _quantile(radius, high)[..., None]
    span = r_high - r_low
    beta = mx.where(
        span > 0,
        mx.clip((radius - r_low) / mx.where(span > 0, span, 1.0), 0.0, 1.0),
        (radius > r_low).astype(mx.float32),
    )
    qf = q.astype(mx.float32) * (1.0 / math.sqrt(D))  # scale once: the bound's ‖q‖ inherits it
    dot = qf @ centroid.swapaxes(-1, -2)  # (B, H, Nq, Ck) base logits
    Cq, Ck = Nq // block_size, Nk // block_size

    def pool(logits: mx.array) -> mx.array:
        return mx.logsumexp(logits.reshape(B, H, Cq, block_size, Ck), axis=3)

    base = pool(dot)
    bound = mx.linalg.norm(qf, axis=-1, keepdims=True) * (radius * beta)[:, :, None, :]
    return base, pool(dot + bound)


def relative_block_mask(log_scores: mx.array, alpha: float) -> mx.array:
    """Keep key blocks whose score is at least ``alpha`` times the row maximum.

    RBS-Attention's selection rule, on log scores (as returned by
    :func:`radius_bounded_block_scores`): keep ``b`` when
    ``log S_b ≥ max_b' log S_b' + log α``. The paper applies it to each branch
    separately (``α = 0.22`` base, ``0.18`` rescue, tuned offline on LLM
    prompts) and unions the masks with ``mx.maximum``.

    Scores must be in the log domain (RBS, or logit-like estimates such as
    :func:`minmax_block_scores`); take ``mx.log`` of mass estimates such as
    :func:`antidiagonal_block_scores` first. A row whose scores are all equal
    (including all ``-inf``) keeps every block; a NaN row keeps none, which
    :func:`~mlx_arsenal.attention.block_sparse_attention` answers with zeros
    when it does not compensate.

    Args:
        log_scores: ``(B, H, Cq, Ck)`` log block scores.
        alpha: Relative threshold in ``(0, 1]``; ``1`` keeps only the maximum.

    Returns:
        ``(B, H, Cq, Ck)`` float32 additive mask (``0`` kept, ``-inf`` skipped).
    """
    if log_scores.ndim != 4:
        raise ValueError(
            f"log_scores must have rank 4 (B, H, Cq, Ck), got shape {tuple(log_scores.shape)}"
        )
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    s = log_scores.astype(mx.float32)
    keep = s >= mx.max(s, axis=-1, keepdims=True) + math.log(alpha)
    return mx.where(keep, 0.0, float("-inf")).astype(mx.float32)


def _block_means(x: mx.array, block_size: int) -> mx.array:
    """Float32 mean of every block of ``block_size`` tokens; the last block may be partial."""
    B, H, N, D = x.shape
    nb = -(-N // block_size)
    pad = nb * block_size - N
    xf = x.astype(mx.float32)
    if pad:
        xf = mx.pad(xf, [(0, 0), (0, 0), (0, pad), (0, 0)])
    sums = xf.reshape(B, H, nb, block_size, D).sum(axis=3)
    lengths = mx.minimum(block_size, N - mx.arange(nb) * block_size).astype(mx.float32)
    return sums / lengths[:, None]


def centroid_threshold_block_mask(
    q: mx.array,
    k: mx.array,
    *,
    tau: float,
    block_size: int = 64,
    band: int = 1,
    scale: float | None = None,
) -> mx.array:
    """Keep key blocks whose centroid score clears a per-row ``mean + τ·std`` threshold.

    Sol-Attn's routing rule (arXiv 2607.24027: Eq. 4 with the diagonal
    estimator of Appendix B, Eq. 15). Every
    block of ``block_size`` consecutive tokens is summarized by its mean
    query ``q̄_i`` and mean key ``k̄_j`` (the last block may be partial), and
    key block ``j`` is kept for query block ``i`` when::

        q̄_i · k̄_j  >  q̄_i · μ + τ · sqrt(Σ_d q̄_{i,d}² σ_d²)

    where ``μ`` and ``σ²`` are the mean and per-dimension variance of the key
    centroids of that (batch, head). The right-hand side estimates the mean
    and standard deviation of row ``i``'s centroid scores, treating the key
    dimensions as independent. Blocks with ``|i - j| <= band`` are always
    kept. Scores are compared in ``scale · log2(e)`` units with a ``1e-6``
    floor under the square root. The band and the floor are implementation
    choices that match the ltx-2-mlx port; the paper has neither.

    Sol's LTX-2.5 configuration uses ``τ = 1.0, 1.25, 1.5`` over its three
    refine steps; such schedules, dense first blocks and extra forced blocks
    (union them with ``mx.maximum``) stay with the caller.

    Args:
        q: ``(B, H, Nq, D)`` queries in block order.
        k: ``(B, H, Nk, D)`` keys in block order, same ``(B, H)``.
        tau: Threshold in standard deviations. ``-inf`` keeps every block;
            ``+inf`` and NaN are rejected.
        block_size: Tokens per block, ``>= 1``.
        band: Neighbour blocks always kept on each side of the diagonal,
            ``>= 0``.
        scale: Logit scale. Defaults to ``1 / sqrt(D)``.

    Returns:
        ``(B, H, ceil(Nq / block_size), ceil(Nk / block_size))`` float32
        additive mask (``0`` kept, ``-inf`` skipped), ready for
        :func:`~mlx_arsenal.attention.block_sparse_attention`.
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"q and k must have rank 4, got {q.ndim} and {k.ndim}")
    if k.shape[:2] != q.shape[:2]:
        raise ValueError(f"q and k must share (batch, heads), got {q.shape[:2]} and {k.shape[:2]}")
    D = q.shape[3]
    if k.shape[3] != D:
        raise ValueError(f"q and k head dim differ: {D} vs {k.shape[3]}")
    if q.shape[2] == 0 or k.shape[2] == 0:
        raise ValueError(
            f"query and key sequences must be non-empty, got {q.shape[2]}, {k.shape[2]}"
        )
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if band < 0:
        raise ValueError(f"band must be >= 0, got {band}")
    if math.isnan(tau) or tau == math.inf:
        raise ValueError(f"tau must be finite or -inf, got {tau}")
    qc = _block_means(q, block_size)
    kc = _block_means(k, block_size)
    Cq, Ck = qc.shape[2], kc.shape[2]
    if tau == -math.inf:
        return mx.zeros((*q.shape[:2], Cq, Ck), dtype=mx.float32)
    c = (1.0 / math.sqrt(D) if scale is None else scale) * math.log2(math.e)
    k_mean = kc.mean(axis=2, keepdims=True)  # (B, H, 1, D)
    k_var = ((kc - k_mean) ** 2).mean(axis=2, keepdims=True)
    row_mean = (qc * k_mean).sum(-1)  # (B, H, Cq)
    row_var = (qc * qc * k_var).sum(-1)
    thr = row_mean * c + tau * mx.sqrt(mx.maximum(row_var, 0.0) * c * c + 1e-6)
    scores = (qc @ kc.swapaxes(-1, -2)) * c
    near = mx.abs(mx.arange(Cq)[:, None] - mx.arange(Ck)[None, :]) <= band
    keep = (scores > thr[..., None]) | near
    return mx.where(keep, 0.0, float("-inf")).astype(mx.float32)


def _pad_blocks(x: mx.array, block_size: int) -> tuple[mx.array, mx.array]:
    """Zero-padded float32 ``(B, H, nb, block_size, D)`` blocks and the token validity."""
    B, H, N, D = x.shape
    nb = -(-N // block_size)
    pad = nb * block_size - N
    xf = x.astype(mx.float32)
    if pad:
        xf = mx.pad(xf, [(0, 0), (0, 0), (0, pad), (0, 0)])
    valid = (mx.arange(nb * block_size) < N).reshape(nb, block_size)
    return xf.reshape(B, H, nb, block_size, D), valid


def skip_error_block_scores(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    block_size: int = 64,
    head_energy: mx.array | None = None,
    scale: float | None = None,
) -> mx.array:
    """TriTile's predicted error of replacing each key block by its centroid.

    :func:`~mlx_arsenal.attention.block_sparse_attention` with
    ``compensate=True`` replaces a skipped key block by its mean key (with a
    ``log L`` logit bias) and its mean value. Mass scores rank blocks by how
    much attention they carry; TriTile (arXiv 2610.35706) ranks them by how
    much that replacement would change the output. Per query block ``I`` and
    key block ``β``, with ``s`` the logit scale::

        J = 1 − exp(−s²·‖q‖²·tr Σ_K / 2D)        lost softmax weight
        R = s·‖q‖·‖Σ_KV‖_F / (√D·‖v̄‖)            mean-value shift
        E = m̃·(J + R)·√w_h

    ``‖q‖²`` is the mean squared query norm of ``I``; ``Σ_K`` and ``Σ_KV``
    are the key covariance and key-value covariance of ``β``, ``v̄`` its mean
    value (norm floored at ``1e-6``). The block mass ``m̃`` averages two
    estimates that each sum to 1 over the row: the mean query against every
    key with a query-variance correction, and every query against the
    ``log L``-biased centroids, divided by ``1 − J``. ``w_h`` is the head's
    output energy relative to the mean over heads, so errors compare across
    heads.

    Higher is worse to skip. Keep a fixed budget with
    :func:`top_k_block_mask`, or apply TriTile's single price ``π`` across
    heads and lengths, which keeps a block when ``Ck·E ≥ π``
    (``Ck = ceil(Nk / block_size)``)::

        mask = mx.where(Ck * err >= price, 0.0, -mx.inf)

    The paper fixes ``α = 0.22`` and ``c_rf = 3`` for its two NVFP4 tiers;
    with only "exact" and "skip" those constants drop out. Its reported
    prices (0.15, 0.3) are for the three-tier kernel and do not transfer.

    Blocks are ``block_size`` consecutive tokens (the last may be partial),
    one cluster per block: the paper pairs two 64-key clusters per 128-key
    tile and clusters tokens with a PDDP tree first. Permute tokens before
    calling, as for :func:`~mlx_arsenal.attention.block_sparse_attention`.

    It scores every query against every key centroid and the mean query of
    every block against every key, so it holds ``(B, H, Nq, Ck)`` and
    ``(B, H, Cq, Nk)`` float32 tensors: call it per head at video lengths.

    Args:
        q: ``(B, H, Nq, D)`` queries in block order.
        k: ``(B, H, Nk, D)`` keys in block order, same ``(B, H)``.
        v: ``(B, H, Nk, Dv)`` values.
        block_size: Tokens per block, ``>= 1``.
        head_energy: ``(H,)`` or ``(B, H)`` mean squared output norm of each
            head at the layer's previous call, e.g.
            ``mx.mean(mx.sum(o * o, axis=-1), axis=-1)``. Defaults to
            ``‖mean(v)‖²`` per head, the paper's first-call value.
        scale: Logit scale. Defaults to ``1 / sqrt(D)``.

    Returns:
        ``(B, H, ceil(Nq / block_size), ceil(Nk / block_size))`` float32
        predicted relative output errors, non-negative.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"q, k, v must have rank 4, got {q.ndim}, {k.ndim}, {v.ndim}")
    B, H, Nq, D = q.shape
    Nk = k.shape[2]
    if k.shape[:2] != q.shape[:2] or v.shape[:2] != q.shape[:2]:
        raise ValueError(
            f"q, k, v must share (batch, heads), got {q.shape[:2]}, {k.shape[:2]}, {v.shape[:2]}"
        )
    if v.shape[2] != Nk:
        raise ValueError(f"k and v key length differ: {Nk} vs {v.shape[2]}")
    if k.shape[3] != D:
        raise ValueError(f"q and k head dim differ: {D} vs {k.shape[3]}")
    if Nq == 0 or Nk == 0:
        raise ValueError(f"query and key sequences must be non-empty, got Nq={Nq}, Nk={Nk}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if head_energy is not None and tuple(head_energy.shape) not in ((H,), (B, H)):
        raise ValueError(
            f"head_energy must have shape ({H},) or ({B}, {H}), got {head_energy.shape}"
        )
    s = 1.0 / math.sqrt(D) if scale is None else scale
    neg = float("-inf")

    qb, q_ok = _pad_blocks(q, block_size)  # (B, H, Cq, bs, D)
    kb, k_ok = _pad_blocks(k, block_size)
    vb, _ = _pad_blocks(v, block_size)
    qn = q_ok.sum(-1).astype(mx.float32)  # (Cq,) tokens per block
    kn = k_ok.sum(-1).astype(mx.float32)
    q_bar = qb.sum(3) / qn[:, None]  # padding is zero
    q_sq = (qb * qb).sum((3, 4)) / qn  # (B, H, Cq) mean ‖q‖²
    q_var = mx.maximum(q_sq - (q_bar * q_bar).sum(-1), 0.0)
    k_bar = kb.sum(3) / kn[:, None]
    v_bar = vb.sum(3) / kn[:, None]
    kc = (kb - k_bar[:, :, :, None]) * k_ok[:, :, None]
    vc = (vb - v_bar[:, :, :, None]) * k_ok[:, :, None]
    k_tr = (kc * kc).sum((3, 4)) / kn  # (B, H, Ck) tr Σ_K
    # ‖K̃ᵀṼ‖_F² through the two (bs, bs) Gram matrices: cheaper than D × Dv.
    gram = (kc @ kc.swapaxes(-1, -2)) * (vc @ vc.swapaxes(-1, -2))
    kv_fro = mx.sqrt(mx.maximum(gram.sum((3, 4)), 0.0)) / kn
    v_norm = mx.maximum(mx.linalg.norm(v_bar, axis=-1), 1e-6)

    # x = −log(1 − J), kept in the log domain so 1/(1 − J) cannot overflow.
    x = (s * s / (2.0 * D)) * q_sq[..., None] * k_tr[:, :, None, :]  # (B, H, Cq, Ck)
    J = -mx.expm1(-x)
    R = (s / math.sqrt(D)) * mx.sqrt(q_sq)[..., None] * (kv_fro / v_norm)[:, :, None, :]

    # Mass a: mean query against every key, with the query-variance correction.
    kf = kb.reshape(B, H, -1, D)
    corr = (s * s / (2.0 * D)) * q_var[..., None] * (kf * kf).sum(-1)[:, :, None, :]
    la = s * (q_bar @ kf.swapaxes(-1, -2)) + corr  # (B, H, Cq, Ck·bs)
    la = mx.where(k_ok.reshape(-1), la, neg).reshape(*la.shape[:3], -1, block_size)
    a = mx.softmax(mx.logsumexp(la, axis=-1), axis=-1)
    # Mass b: every query against the log L-biased centroids, averaged per block.
    lb = s * (qb.reshape(B, H, -1, D) @ k_bar.swapaxes(-1, -2)) + mx.log(kn)
    pb = mx.softmax(lb, axis=-1) * q_ok.reshape(-1)[:, None]
    pb = pb.reshape(B, H, -1, block_size, pb.shape[-1]).sum(3) / qn[:, None]
    b = mx.softmax(mx.log(pb) + x, axis=-1)
    mass = 0.5 * (a + b)

    if head_energy is None:
        energy = (mx.mean(v.astype(mx.float32), axis=2) ** 2).sum(-1)  # (B, H)
    else:
        energy = mx.broadcast_to(head_energy.astype(mx.float32), (B, H))
    w = energy / mx.maximum(mx.mean(energy, axis=-1, keepdims=True), 1e-30)
    return mass * (J + R) * mx.sqrt(w)[..., None, None]

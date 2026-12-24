"""Sparse-block compensation: dense reference implementations.

Block-sparse attention drops (query cluster, key cluster) blocks. Two
training-free methods recover part of the dropped signal:

- **SVG-EAR** (arXiv 2603.08982): each skipped key is replaced by its
  cluster centroid, so the output stays a softmax average over the full
  key set. See :func:`centroid_compensated_attention`. SPADE (arXiv
  2612.33740) and Spark-H3 (arXiv 2611.24256) summarize the cluster at a
  real query instead of the zero query: ``anchor="mean"``.
- **SparsePR** (arXiv 2608.18484): a few exact "probe" rows are computed
  densely and a ridge regression predicts the residual on the other rows.
  See :func:`probe_residual_correction` and :func:`select_probe_rows`.

MLX has no block-sparse kernel, so everything here runs dense: these are
quality tools and numerical references, not speedups. For contiguous token
blocks, :func:`~mlx_arsenal.attention.block_sparse_attention` is the call
site a block-sparse kernel plugs into (ADR-0002). Clusters are
caller-provided integer labels; :func:`tile_labels` gives the labels that
match the shipped Sliding Tile Attention masks.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Literal, cast

import mlx.core as mx

from mlx_arsenal._typing import item_float, item_int
from mlx_arsenal.attention._thw import thw_coords as _thw_coords
from mlx_arsenal.attention._thw import validate_thw as _validate_thw

_STD_FLOOR = 1e-6
#: Most mask elements one dense SDPA call materializes; longer inputs run in
#: chunks of query rows, which bounds the dense backend's peak memory.
_MASK_ELEMENTS = 2**30

#: Query at which a skipped cluster is summarized: the zero query or the head's mean query.
Anchor = Literal["zero", "mean"]


def tile_labels(T: int, H: int, W: int, *, tile: tuple[int, int, int]) -> mx.array:
    """Cluster label of every token for a `(tt, th, tw)` tiling of a video grid.

    The label of token `(t, h, w)` is the row-major index of its tile in the
    `(T // tt, H // th, W // tw)` tile grid; tokens are in T-major order.
    Labels line up with :func:`~mlx_arsenal.attention.sliding_tile_block_mask`
    evaluated at tile resolution, which yields the matching cluster-level
    block mask:

    ```python
    labels = tile_labels(T, H, W, tile=(tt, th, tw))
    block_mask = sliding_tile_block_mask(T // tt, H // th, W // tw, tile=(1, 1, 1), window=window)
    ```

    Args:
        T: Number of frames. Must be divisible by `tile[0]`.
        H: Latent height. Must be divisible by `tile[1]`.
        W: Latent width. Must be divisible by `tile[2]`.
        tile: `(tt, th, tw)` tile dims, all positive.

    Returns:
        `(T*H*W,)` int32 labels in `[0, (T//tt) * (H//th) * (W//tw))`.
    """
    _validate_thw(T, H, W)
    tt, th, tw = tile
    if tt <= 0 or th <= 0 or tw <= 0:
        raise ValueError(f"tile dims must be positive, got {tile}")
    if T % tt or H % th or W % tw:
        raise ValueError(f"(T, H, W)={(T, H, W)} not divisible by tile={tile}")
    t_flat, h_flat, w_flat = _thw_coords(T, H, W)
    gh, gw = H // th, W // tw
    t_tile = mx.floor_divide(t_flat, tt)
    h_tile = mx.floor_divide(h_flat, th)
    w_tile = mx.floor_divide(w_flat, tw)
    return ((t_tile * gh + h_tile) * gw + w_tile).astype(mx.int32)


def _cluster_labels(labels: mx.array, B: int, H: int, S: int, C: int, name: str) -> mx.array:
    """Validate `(S,)` / `(B, H, S)` integer labels in `[0, C)`.

    Returns int32 labels of shape `(1, 1, S)` or `(B, H, S)`: shared labels stay
    shared so that masks built from them are not materialized per head.
    """
    if not mx.issubdtype(labels.dtype, mx.integer):
        raise ValueError(f"{name} must have an integer dtype, got {labels.dtype}")
    if tuple(labels.shape) not in ((S,), (B, H, S)):
        raise ValueError(f"{name} must have shape ({S},) or {(B, H, S)}, got {tuple(labels.shape)}")
    lo, hi = item_int(mx.min(labels)), item_int(mx.max(labels))
    if lo < 0 or hi >= C:
        raise ValueError(f"{name} values must lie in [0, {C}), got range [{lo}, {hi}]")
    labels = labels.astype(mx.int32)
    return labels if labels.ndim == 3 else labels.reshape(1, 1, S)


def centroid_compensated_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    q_labels: mx.array,
    k_labels: mx.array,
    block_mask: mx.array,
    scale: float | None = None,
    anchor: Anchor = "zero",
) -> mx.array:
    """Block-sparse attention with skipped blocks compensated by key centroids (SVG-EAR).

    Queries and keys are grouped into clusters by integer labels. For every
    (query cluster, key cluster) block kept by `block_mask`, attention is
    exact. For a skipped block, each key and value is replaced by the mean
    key and mean value of its cluster. The result is exactly dense attention
    over that modified key set, so every output row is still a convex
    softmax average — skipped blocks are approximated, not dropped.

    Keys of one cluster share a single centroid logit, so the skipped part
    collapses to one extra key per cluster carrying a `log n_c` bias
    (`n_c` = cluster size). The implementation therefore runs one
    `mx.fast.scaled_dot_product_attention` over `[K; K̄]` / `[V; V̄]` with an
    additive `(Sq, Sk + Ck)` mask. It is dense — no speedup — and meant as a
    quality tool and a reference for a future block-sparse kernel. The mask
    is built once when labels are `(S,)` and `block_mask` has no per-batch or
    per-head dims; per-head labels or masks materialize it `B·H` times.

    With `block_mask` all `0` this is exact dense attention; with it all
    `-inf`, attention over the cluster centroids only.

    **Anchor.** The mean key, mean value and `log n_c` are what a cluster
    looks like from the zero query: exact there, and looser as queries move
    away. `anchor="mean"` summarizes it from the head's mean query `r`
    instead (SPADE, arXiv 2612.33740; Spark-H3, arXiv 2611.24256; written
    from the papers). With `w = softmax(s·r·k)` over the members of the
    cluster and `s` the logit scale:

    ```text
    k* = Σ w·k      v* = Σ w·v      bias = logsumexp(s·r·k) − s·r·k*
    ```

    The summary is exact at `q = r`, and in between it never overestimates
    the cluster's softmax mass. Block routing and the per-query cost do not
    change; the additive mask then differs per batch and head.

    Args:
        q: `(B, H, Sq, D)` queries.
        k: `(B, H, Sk, D)` keys. Same `(B, H)` as `q` (GQA not supported).
        v: `(B, H, Sk, Dv)` values.
        q_labels: `(Sq,)` or `(B, H, Sq)` integer query-cluster labels in `[0, Cq)`.
        k_labels: `(Sk,)` or `(B, H, Sk)` integer key-cluster labels in `[0, Ck)`.
            A cluster with no member contributes nothing.
        block_mask: `(..., Cq, Ck)` additive mask with entries `0` (block
            computed exactly) or `-inf` (block skipped and compensated),
            broadcastable to `(B, H, Cq, Ck)`. For Sliding Tile Attention,
            see :func:`tile_labels`.
        scale: Logit scale. Defaults to `1 / sqrt(D)`.
        anchor: Query the skipped clusters are summarized at: `"zero"`
            (centroids) or `"mean"` (the mean of `q` over its tokens, per
            batch and head).

    Returns:
        `(B, H, Sq, Dv)` attention output, in the dtype
        `mx.fast.scaled_dot_product_attention` returns for `q, k, v`: `q.dtype`
        when they share it, their promoted type otherwise (e.g. bfloat16 `q`
        with float16 `k, v` gives float32).

    Note:
        The mask is built in `q.dtype` (SDPA rejects a mask wider than its
        output). In bfloat16 the `log n_c` bias is therefore rounded to half
        a bfloat16 ulp: at most 1/64 in logit units for `55 ≤ n_c < 2981`
        (`4 ≤ log n_c < 8`), i.e. up to ~1.6% on that centroid's weight — the
        same order as the rounding of the bfloat16 `q·k` logits themselves.
        Pass float32 inputs when this tool is used as a numerical reference.

        Long inputs run in chunks of query rows, each with a mask of at most
        2^30 elements; the result does not depend on the chunking.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"q, k, v must have rank 4, got {q.ndim}, {k.ndim}, {v.ndim}")
    B, H, Sq, D = q.shape
    Sk = k.shape[2]
    if k.shape[:2] != q.shape[:2] or v.shape[:2] != q.shape[:2]:
        raise ValueError(
            f"q, k, v must share (batch, heads), got {q.shape[:2]}, {k.shape[:2]}, {v.shape[:2]}"
        )
    if v.shape[2] != Sk:
        raise ValueError(f"k and v key length differ: {Sk} vs {v.shape[2]}")
    if k.shape[3] != D:
        raise ValueError(f"q and k head dim differ: {D} vs {k.shape[3]}")
    if Sq == 0 or Sk == 0:
        raise ValueError(f"query and key sequences must be non-empty, got Sq={Sq}, Sk={Sk}")
    _check_anchor(anchor)
    if block_mask.ndim < 2:
        raise ValueError(f"block_mask must have rank >= 2, got shape {tuple(block_mask.shape)}")
    Cq, Ck = block_mask.shape[-2:]
    ql = _cluster_labels(q_labels, B, H, Sq, Cq, "q_labels")
    kl = _cluster_labels(k_labels, B, H, Sk, Ck, "k_labels")

    bm = block_mask.astype(mx.float32)
    kept = mx.equal(bm, 0.0)
    if not mx.all(mx.logical_or(kept, mx.isneginf(bm))).item():
        raise ValueError("block_mask entries must be 0 or -inf")
    lead = tuple(block_mask.shape[:-2])
    lead = (1,) * (2 - len(lead)) + lead
    if len(lead) != 2 or lead[0] not in (1, B) or lead[1] not in (1, H):
        raise ValueError(
            f"block_mask shape {tuple(block_mask.shape)} does not broadcast to {(B, H, Cq, Ck)}"
        )
    s = 1.0 / math.sqrt(D) if scale is None else scale
    return _centroid_attention(q, k, v, ql, kl, kept.reshape(*lead, Cq, Ck), s, anchor)


def _check_anchor(anchor: str) -> None:
    if anchor not in ("zero", "mean"):
        raise ValueError(f'anchor must be "zero" or "mean", got {anchor!r}')


def _anchored_summaries(
    q: mx.array, k: mx.array, v: mx.array, kl: mx.array, onehot_t: mx.array, scale: float
) -> tuple[mx.array, mx.array, mx.array]:
    """Key, value and logit bias of every cluster, summarized at the head's mean query.

    `kl` holds the `(1|B, 1|H, Sk)` labels and `onehot_t` their float32
    `(1|B, 1|H, Ck, Sk)` membership matrix. Returns float32 `(B, H, Ck, D)`,
    `(B, H, Ck, Dv)` and `(B, H, Ck)`; an empty cluster has bias `-inf`.
    """
    B, H, Sk, _ = k.shape
    Ck = onehot_t.shape[-2]
    r = q.astype(mx.float32).mean(axis=2, keepdims=True)  # (B, H, 1, D)
    logits = scale * (r @ k.astype(mx.float32).swapaxes(-1, -2))[..., 0, :]  # (B, H, Sk)
    kl = mx.broadcast_to(kl, (B, H, Sk))
    # Shift by each cluster's own maximum, so that no cluster underflows as a whole.
    b, h = mx.arange(B)[:, None, None], mx.arange(H)[None, :, None]
    top = mx.full((B, H, Ck), float("-inf")).at[b, h, kl].maximum(logits)
    w = mx.expand_dims(mx.exp(logits - mx.take_along_axis(top, kl, axis=-1)), -1)  # (B, H, Sk, 1)
    total = onehot_t @ w  # (B, H, Ck, 1): >= 1, or 0 for an empty cluster
    norm = 1.0 / mx.maximum(total, 1.0)
    k_star = (onehot_t @ (w * k.astype(mx.float32))) * norm
    v_star = (onehot_t @ (w * v.astype(mx.float32))) * norm
    bias = top + mx.log(total[..., 0]) - scale * (k_star * r).sum(axis=-1)
    return k_star, v_star, bias


def _centroid_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    ql: mx.array,
    kl: mx.array,
    keep: mx.array,
    scale: float,
    anchor: Anchor = "zero",
) -> mx.array:
    """Core of :func:`centroid_compensated_attention`, without host-side checks.

    `ql` / `kl` are int32 `(1|B, 1|H, S)` labels in range, `keep` a boolean
    `(1|B, 1|H, Cq, Ck)` block mask; nothing here reads an array on the host.
    """
    Sq, Sk = q.shape[2], k.shape[2]
    Cq, Ck = keep.shape[-2:]
    # Smallest (batch, head) extent the mask actually varies over.
    Lb = max(keep.shape[0], ql.shape[0], kl.shape[0])
    Lh = max(keep.shape[1], ql.shape[1], kl.shape[1])
    if anchor == "mean":  # the bias of a cluster depends on the head's mean query
        Lb, Lh = q.shape[:2]
    keep = mx.broadcast_to(keep, (Lb, Lh, Cq, Ck))

    onehot = mx.equal(mx.expand_dims(kl, -1), mx.arange(Ck)).astype(mx.float32)  # (., ., Sk, Ck)
    onehot_t = onehot.swapaxes(-1, -2)
    if anchor == "mean":
        k_bar, v_bar, bias = _anchored_summaries(q, k, v, kl, onehot_t, scale)
    else:
        counts = onehot.sum(axis=-2)  # (., ., Ck)
        inv_counts = mx.expand_dims(1.0 / mx.maximum(counts, 1.0), -1)
        k_bar = (onehot_t @ k.astype(mx.float32)) * inv_counts  # (B, H, Ck, D)
        v_bar = (onehot_t @ v.astype(mx.float32)) * inv_counts
        bias = mx.log(counts)  # -inf for empty clusters

    kl_b = mx.expand_dims(mx.broadcast_to(kl, (Lb, Lh, Sk)), -2)
    zero = mx.array(0.0, dtype=q.dtype)
    neg_inf = mx.array(float("-inf"), dtype=q.dtype)
    bias = mx.expand_dims(bias, -2).astype(q.dtype)
    k_ext = mx.concatenate([k, k_bar.astype(k.dtype)], axis=2)
    v_ext = mx.concatenate([v, v_bar.astype(v.dtype)], axis=2)

    rows = max(1, _MASK_ELEMENTS // (Lb * Lh * (Sk + Ck)))
    outs = []
    for r0 in range(0, Sq, rows):
        r1 = min(r0 + rows, Sq)
        ql_b = mx.broadcast_to(ql[..., r0:r1], (Lb, Lh, r1 - r0))
        keep_rows = mx.take_along_axis(keep, mx.expand_dims(ql_b, -1), axis=-2)  # (Lb, Lh, r, Ck)
        keep_tok = mx.take_along_axis(keep_rows, kl_b, axis=-1)  # (Lb, Lh, r, Sk)
        tok_mask = mx.where(keep_tok, zero, neg_inf)
        cent_mask = mx.where(keep_rows, neg_inf, bias)
        mask = mx.concatenate([tok_mask, cent_mask], axis=-1)
        outs.append(
            mx.fast.scaled_dot_product_attention(
                q[:, :, r0:r1], k_ext, v_ext, scale=scale, mask=mask
            )
        )
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)


def _middle_out(n: int) -> list[int]:
    """Indices of `range(n)` from the middle outward: mid, mid+1, mid-1, mid+2, ..."""
    mid = (n - 1) // 2
    order = [mid]
    for d in range(1, n):
        if mid + d < n:
            order.append(mid + d)
        if mid - d >= 0:
            order.append(mid - d)
    return order


def select_probe_rows(q_labels: mx.array, num_probes: int) -> tuple[mx.array, mx.array]:
    """Pick probe query rows for :func:`probe_residual_correction`, spread across clusters.

    Round-robin over the non-empty clusters in increasing label order: pass
    `r` takes, from every cluster that still has unused members, its member
    at middle-out rank `r` (positions sorted, middle first, then alternating
    outward), until `num_probes` rows are taken. When the last pass cannot
    serve every cluster, it takes clusters evenly spaced over the label
    range, so fewer probes than clusters still span the whole sequence.

    Deviation from SparsePR, which takes the row nearest to each query-group
    centroid: that needs `q` and per-head groups. This selection depends only
    on the labels, so a single `probe_idx` serves every head. Pass your own
    `probe_idx` to :func:`probe_residual_correction` for another policy.

    Args:
        q_labels: `(Sq,)` non-negative integer query-cluster labels.
        num_probes: Number of rows to pick, in `[1, Sq]`.

    Returns:
        `(probe_idx, weights)`, both `(num_probes,)`: int32 row indices and
        float32 weights `|G_a| / m_a` (cluster size over probes taken from
        that cluster). When every cluster gets at least one probe, the
        weights sum to `Sq`. When `num_probes` is below the number of
        clusters, only the sampled clusters are weighted: the weights sum to
        the total size of those clusters, and unsampled clusters have no
        say in the fit.
    """
    if q_labels.ndim != 1:
        raise ValueError(f"q_labels must be 1D, got shape {tuple(q_labels.shape)}")
    if not mx.issubdtype(q_labels.dtype, mx.integer):
        raise ValueError(f"q_labels must have an integer dtype, got {q_labels.dtype}")
    S = q_labels.shape[0]
    if not 1 <= num_probes <= S:
        raise ValueError(f"num_probes must be in [1, {S}], got {num_probes}")
    labels = cast(list[int], q_labels.tolist())
    if min(labels) < 0:
        raise ValueError("q_labels must be non-negative")

    members: dict[int, list[int]] = {}
    for pos, lab in enumerate(labels):
        members.setdefault(lab, []).append(pos)
    groups = sorted(members)
    orders = {g: [members[g][i] for i in _middle_out(len(members[g]))] for g in groups}

    picks: list[tuple[int, int]] = []
    rank = 0
    while len(picks) < num_probes:
        eligible = [g for g in groups if rank < len(orders[g])]
        remaining = num_probes - len(picks)
        if remaining < len(eligible):
            # Partial pass: spread evenly over the label range instead of taking
            # the lowest labels (T-major tile labels would all be early frames).
            eligible = [eligible[i * len(eligible) // remaining] for i in range(remaining)]
        picks.extend((orders[g][rank], g) for g in eligible)
        rank += 1

    taken = Counter(g for _, g in picks)
    idx = [pos for pos, _ in picks]
    weights = [len(members[g]) / taken[g] for _, g in picks]
    return mx.array(idx, dtype=mx.int32), mx.array(weights, dtype=mx.float32)


def probe_residual_correction(
    o_sparse: mx.array,
    o_probe: mx.array,
    probe_idx: mx.array,
    *,
    rank: int = 16,
    ridge: float = 0.1,
    weights: mx.array | None = None,
) -> mx.array:
    """Repair an approximate attention output from a few exact probe rows (SparsePR).

    The residual `R = O_dense - O_sparse` is measured exactly on the probe
    rows, then predicted on every row by a weighted ridge regression on the
    standardized sparse output, projected onto the top-`rank` principal
    directions of the probe residuals:

    ```text
    B  = (X̄ᵀ W X̄ + ridge·I)⁻¹ X̄ᵀ W R̄          X̄, R̄: standardized / centered probe rows
    Ψ  = top-`rank` right singular vectors of W^½ R̄
    R̂  = μ_R + ((O_sparse - μ_X) / σ_X) B Ψ Ψᵀ
    out = O_sparse + R̂                          probe rows replaced by `o_probe`
    ```

    Works with any approximate attention (hard-dropped block-sparse, masked,
    centroid-compensated). The correction is additive: rows are **not**
    renormalized, so the output is no longer a convex softmax average. The
    fit is stateless — SparsePR refits on every call — and runs per
    (batch, head) in float32; the solve and SVD use the CPU stream (MLX has
    no GPU kernels for them). Get the exact probe rows with one dense call:

    ```python
    o_probe = mx.fast.scaled_dot_product_attention(q[:, :, probe_idx], k, v, scale=scale)
    ```

    Deviations from the paper: weights are normalized to sum to 1 (so
    `ridge` does not scale with the number of probes), and the optional
    blend factor and norm cap of the reference code (off by default there)
    are not exposed.

    Args:
        o_sparse: `(B, H, S, Dv)` approximate attention output.
        o_probe: `(B, H, P, Dv)` exact attention output at rows `probe_idx`.
        probe_idx: `(P,)` distinct integer row indices in `[0, S)`. See
            :func:`select_probe_rows`.
        rank: Rank of the residual projection, in `[1, min(P, Dv)]`.
        ridge: Ridge strength, `> 0`.
        weights: `(P,)` non-negative per-probe weights with a positive sum.
            Defaults to uniform.

    Returns:
        `(B, H, S, Dv)` corrected output in `o_sparse.dtype`.
    """
    if o_sparse.ndim != 4:
        raise ValueError(f"o_sparse must have rank 4, got shape {tuple(o_sparse.shape)}")
    B, H, S, Dv = o_sparse.shape
    if probe_idx.ndim != 1:
        raise ValueError(f"probe_idx must be 1D, got shape {tuple(probe_idx.shape)}")
    if not mx.issubdtype(probe_idx.dtype, mx.integer):
        raise ValueError(f"probe_idx must have an integer dtype, got {probe_idx.dtype}")
    P = probe_idx.shape[0]
    if P == 0:
        raise ValueError("probe_idx must be non-empty")
    if tuple(o_probe.shape) != (B, H, P, Dv):
        raise ValueError(f"o_probe must have shape {(B, H, P, Dv)}, got {tuple(o_probe.shape)}")
    idx_list = cast(list[int], probe_idx.tolist())
    if min(idx_list) < 0 or max(idx_list) >= S:
        raise ValueError(f"probe_idx values must lie in [0, {S})")
    if len(set(idx_list)) != P:
        raise ValueError("probe_idx values must be distinct")
    if not ridge > 0:
        raise ValueError(f"ridge must be > 0, got {ridge}")
    if not 1 <= rank <= min(P, Dv):
        raise ValueError(f"rank must be in [1, min(P, Dv)] = [1, {min(P, Dv)}], got {rank}")
    if weights is None:
        w = mx.full((P,), 1.0 / P)
    else:
        if tuple(weights.shape) != (P,):
            raise ValueError(f"weights must have shape ({P},), got {tuple(weights.shape)}")
        w = weights.astype(mx.float32)
        if item_float(mx.min(w)) < 0:
            raise ValueError("weights must be non-negative")
        total = item_float(mx.sum(w))
        if not total > 0:
            raise ValueError("weights must have a positive sum")
        w = w / total

    idx = probe_idx.astype(mx.int32)
    xs = o_sparse.astype(mx.float32)
    X = mx.take(xs, idx, axis=2)  # (B, H, P, Dv)
    R = o_probe.astype(mx.float32) - X
    wc = mx.expand_dims(w, -1)  # (P, 1)
    mu_x = (wc * X).sum(axis=2, keepdims=True)
    sx = mx.maximum(mx.sqrt((wc * mx.square(X - mu_x)).sum(axis=2, keepdims=True)), _STD_FLOOR)
    mu_r = (wc * R).sum(axis=2, keepdims=True)
    Xb = (X - mu_x) / sx
    Rb = R - mu_r
    XtW = (Xb * wc).swapaxes(-1, -2)  # (B, H, Dv, P)
    gram = XtW @ Xb + ridge * mx.eye(Dv)
    coef = mx.linalg.solve(gram, XtW @ Rb, stream=mx.cpu)  # (B, H, Dv, Dv)
    _, _, vt = mx.linalg.svd(mx.sqrt(wc) * Rb, stream=mx.cpu)
    psi = vt[..., :rank, :].swapaxes(-1, -2)  # (B, H, Dv, rank)
    proj = coef @ psi @ psi.swapaxes(-1, -2)
    out = xs + mu_r + ((xs - mu_x) / sx) @ proj
    out[:, :, idx, :] = o_probe.astype(mx.float32)
    return out.astype(o_sparse.dtype)

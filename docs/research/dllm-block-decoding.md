# dLLM block decoding

Research notes on decoding masked diffusion language models (dLLMs) and how
`mlx-arsenal` exposes the reusable part. This page documents a pattern and
its fit with the library; it does not open an ADR.

## The pattern

Masked (absorbing-state) dLLMs start from a canvas of `[MASK]` tokens and
decode by repeating one step: run the model on the whole canvas, propose a
token for every masked position, and **commit** a subset of the proposals.
Block (semi-autoregressive) decoding restricts each step to one block of
positions, left to right, which enables caching of the finished prefix.

Every framework that implements this — Fast-dLLM, dInfer, SGLang, LMDeploy,
the LLaDA and Dream reference code — splits the step the same way:

1. **Statistics** of the logits: proposed token, its probability, entropy.
2. **A commit rule**: rank the masked positions, then commit a prefix of the
   ranking until a stopping rule fires (a fixed count, a confidence
   threshold, a confidence-dependent count, an entropy budget).
3. **A schedule**: per-step quotas and the block boundaries.

The model forward, the KV cache, the attention mask, special tokens and
stopping stay with the model. That split matches this library's doctrine,
so the commit step is exposed as pure functions and the loop stays with the
caller.

## What `mlx-arsenal` ships

`mlx_arsenal.diffusion`:

| Function | Role | Reference |
|---|---|---|
| `token_stats` | `(x0, prob, entropy)` per position, float32, NaN-safe; greedy or Gumbel-max sampling with an explicit key; `suppress_ids` | Fast-dLLM / LLaDA `add_gumbel_noise` + `low_confidence` |
| `threshold_transfer` | commit `confidence >= τ` (or `> τ` with `strict=True`), force exactly one if none pass | Fast-dLLM `get_transfer_index`, SGLang LowConfidence, LLaDA2.x `generate` (strict) |
| `topk_transfer` | commit the `k` most confident, `k` per row | LLaDA / Fast-dLLM fixed quota |
| `factor_transfer` | longest prefix with `(i+1)(1 − c_(i)) ≤ f` | Fast-dLLM `get_transfer_index_dynamic` |
| `entropy_bound_transfer` | longest low-entropy prefix with `Σ_{j<i} H_(j) ≤ γ` | EB-Sampler, DiffusionGemma acceptance |
| `frontier_transfer` | confident run from the leftmost candidate; falls back to that candidate | "Fast at the Frontier" frontier-only rule and fallback |
| `prefix_budget_transfer` | leftmost candidates while `Σ cost ≤ budget`, in position order | SGLang `PrefixBudget` (PR #55181) |
| `edit_transfer` | revise committed tokens when `x0 ≠ token` and `p > τ_edit` | LLaDA2.1/2.2 `editing_threshold`, Nemotron-Labs, SGLang JointThreshold |
| `token_prob`, `drift_probe_masks`, `drift_remask` | re-score committed tokens under stride-class probe forwards, remask those whose confidence dropped | CoDR `generation.py` (`drift_threshold`, `num_partitions`) |
| `apply_block_edits` | consume DELETE / SPLIT tokens in a fixed-length block, tracking original masks | LLaDA2.2, SGLang `JointThresholdInDel` |
| `linear_temperature`, `uniform_canvas`, `renoise`, `StableConfidentStopping` | uniform-noise decoding: temperature schedule, random canvas, re-noising, stable-and-confident stop | Hugging Face `generation_diffusion_gemma.py` |
| `transfer_schedule` | `(B, steps)` linear quotas | Fast-dLLM / LLaDA `get_num_transfer_tokens` |
| `block_ranges` | block boundaries, prompt-relative or absolute-aligned | dInfer `BlockIterator` (`start_block_align`) |

`mlx_arsenal.attention.block_causal_mask` builds the mask block-diffusion
models are trained with: bidirectional inside a block, causal across blocks,
aligned on absolute positions.

## Reference loop

A minimal threshold-based block decoder. `model(x)` is the caller's forward
returning `(B, L, V)` logits; everything model-specific (mask id, attention
mask, cache, EOS handling) is the caller's. The test suite executes this
exact block.

<!-- reference-loop -->
```python
import mlx.core as mx

from mlx_arsenal.diffusion import block_ranges, threshold_transfer, token_stats


def decode(model, prompt, *, gen_len, block_len, mask_id, threshold=0.9):
    """Fill `gen_len` masked tokens after `prompt` (B, P), one block at a time."""
    B, P = prompt.shape
    x = mx.concatenate([prompt, mx.full((B, gen_len), mask_id, dtype=prompt.dtype)], axis=1)
    positions = mx.arange(P + gen_len)
    forwards = 0
    for start, end in block_ranges(P, gen_len, block_len):
        in_block = (positions >= start) & (positions < end)
        while True:
            candidates = (x == mask_id) & in_block
            if not mx.any(candidates).item():
                break
            logits = model(x)  # caller: attention mask, KV cache, ...
            forwards += 1
            stats = token_stats(logits, suppress_ids=[mask_id])
            commit = threshold_transfer(stats.prob, candidates, threshold)
            x = mx.where(commit, stats.x0.astype(x.dtype), x)
    return x, forwards
```

Swap the commit rule to change the sampler:

- LLaDA fixed quota: `topk_transfer(stats.prob, candidates, schedule[:, step])`
  with `schedule = transfer_schedule(mx.sum(candidates, axis=1), steps)`
  computed at the start of each block.
- Fast-dLLM factor: `factor_transfer(stats.prob, candidates, factor)`.
- EB-Sampler: `entropy_bound_transfer(stats.entropy, candidates, gamma)`.
- LLaDA2.x reference: `threshold_transfer(stats.prob, candidates, 0.95, strict=True)`.
- Frontier only: `frontier_transfer(stats.prob, candidates, tau)`.
- Prefix budget: `prefix_budget_transfer(-mx.log(stats.prob), candidates, eta)`.
- Sampling: `token_stats(logits, temperature=t, key=k)` with a fresh key per
  step (`mx.random.split`).

**Attention layout is model-specific.**

- Block-causal models (LLaDA2.x, SDAR): use `block_ranges(..., align=True)`
  and `block_causal_mask(L, block_len)` over the window. The LLaDA2.x
  reference re-runs the full window each step with exactly this mask; a
  prefix KV cache of the finished blocks is equivalent.
- Nemotron-Labs Diffusion (`causal_context=True`) is **not** block-causal:
  its prefix is encoded causally token by token (`causal_mask`, also used to
  seed each block's first token), and only the current block attends
  bidirectionally on top of that cache.
- Bidirectional models (LLaDA 1.x, Dream) attend to the whole canvas.

**Mask conventions.** `mlx_arsenal.attention` masks are additive (`0`
attend, `-inf` blocked), as `mx.fast.scaled_dot_product_attention` expects.
Runtimes that take a boolean or 0/1 *keep* mask — mlx-vlm's `mask=`,
Hugging Face `attention_mask` — read an additive mask inverted, silently;
pass `block_causal_mask(...) == 0` to them.

## Token editing (LLaDA2.1)

LLaDA2.1/2.2 and Nemotron-Labs Diffusion also revise committed tokens: after
the mask commit, a committed position outside the prompt takes the new
prediction when it differs and its confidence exceeds `editing_threshold`.
A block ends when it has no mask and no edit happened, or after
`max_post_steps` extra passes once it is full. This is the LLaDA2.1
reference loop minus its `eos_early_stop` option and final cut at the first
EOS (it re-runs the window each step with `block_causal_mask`, which is the
model's job here). Like the reference, it is written for batch 1: with
`B > 1` the rows share the loop's termination, so a finished row keeps
receiving edit passes while another row still has masks. The test suite
executes this exact block.

<!-- editing-loop -->
```python
import mlx.core as mx

from mlx_arsenal.diffusion import block_ranges, edit_transfer, threshold_transfer, token_stats


def decode_with_editing(model, prompt, *, gen_len, block_len, mask_id, threshold=0.95,
                        editing_threshold=0.9, max_post_steps=16):
    """LLaDA2.1-style block decoding with token-to-token editing."""
    B, P = prompt.shape
    total = -(-(P + gen_len) // block_len) * block_len  # whole blocks
    x = mx.concatenate([prompt, mx.full((B, total - P), mask_id, dtype=prompt.dtype)], axis=1)
    positions = mx.arange(total)
    forwards = 0
    for start, end in block_ranges(P, total - P, block_len, align=True):
        in_block = ((positions >= start) & (positions < end) & (positions >= P))[:end]
        post_steps = 0
        while True:
            window = x[:, :end]
            masked = (window == mask_id) & in_block
            has_mask = mx.any(masked).item()
            if not has_mask:
                post_steps += 1
                if post_steps > max_post_steps:
                    break
            stats = token_stats(model(window))  # caller: block_causal_mask(end, block_len)
            forwards += 1
            commit = threshold_transfer(stats.prob, masked, threshold, strict=True)
            editable = in_block & ~masked
            edit = edit_transfer(stats.x0, stats.prob, window, editable, editing_threshold)
            window = mx.where(commit | edit, stats.x0.astype(x.dtype), window)
            x = mx.concatenate([window, x[:, end:]], axis=1)
            if not has_mask and not mx.any(edit).item():
                break
    return x[:, P : P + gen_len], forwards
```

## Insertion and deletion (LLaDA2.2)

LLaDA2.2 adds two structural tokens. DELETE removes its position, so the
rest of the block shifts left and the block is padded with masks; SPLIT
inserts a mask before the token it overwrites. The block keeps its length.
SGLang's `JointThresholdInDel` (merged 2026-10-08) specifies the inference
rule; one step of it, without the anti-loop resampling, is below. While
original masks remain, a step must commit `1 + introduced masks`
positions, so at least one original mask is resolved even when edits keep
adding masks. Original masks whose argmax is the mask token are re-argmaxed
without it. The final cleanup forbids the mask, DELETE and SPLIT tokens and
commits every remaining mask.

The budget around it stays with the caller: SGLang counts steps with no
original mask left (cumulatively) and triggers the cleanup at
`max_post_edit_steps`, or after `block_size + max_post_edit_steps` steps;
the Hugging Face reference resets that count whenever an original mask
reappears. The anti-loop (re-sampling the least confident changing
position when a block state repeats; deterministic in SGLang, random in
the reference) needs a set of seen blocks, which is Python-side state.
`final` is one flag for the whole batch, while SGLang decides the cleanup
per row: rows that reach it at different steps are stepped separately.
With `max_post_edit_steps == 0`, SGLang runs the cleanup in the same update
as the step that selects the last original masks; here it takes one more
step. The test suite checks this block against a transcription of SGLang's
step.

<!-- indel-step -->
```python
import mlx.core as mx

from mlx_arsenal.diffusion import apply_block_edits, edit_transfer, threshold_transfer, topk_transfer


def indel_step(logits, block, is_orig, *, prompt_len, mask_id, delete_id, split_id,
               threshold=0.5, editing_threshold=0.0, final=False):
    """One LLaDA2.2 InDel step (SGLang JointThresholdInDel, without anti-loop)."""
    B, L, V = logits.shape
    logits = logits.astype(mx.float32)
    probs = mx.softmax(logits, axis=-1)
    vocab = mx.arange(V)
    suffix = mx.arange(L)[None] >= mx.array(prompt_len).reshape(-1, 1)  # int or (B,)
    masked = (block == mask_id) & suffix
    orig = is_orig & masked
    x = mx.argmax(logits, axis=-1)
    if not final:  # an original mask must not be "resolved" back to MASK
        no_mask = mx.argmax(mx.where(vocab == mask_id, -mx.inf, logits), axis=-1)
        x = mx.where(orig & (x == mask_id), no_mask, x)
    p = mx.take_along_axis(probs, x[..., None], axis=-1)[..., 0]
    if final:
        m2t = masked
    else:
        n_orig = orig.sum(axis=1)
        k = (1 + masked.sum(axis=1) - n_orig).astype(mx.int32)
        high = threshold_transfer(p, masked, threshold, strict=True, force_one=False)
        # With no original mask left, k exceeds the mask count: top-k takes them all.
        m2t = mx.where((high.sum(axis=1) >= k)[:, None], high, topk_transfer(p, masked, k))
    t2t = edit_transfer(x, p, block, suffix & ~masked, editing_threshold)
    write = m2t | t2t
    if final:  # no MASK / DELETE / SPLIT in the cleanup
        banned = (vocab == mask_id) | (vocab == delete_id) | (vocab == split_id)
        clean = mx.argmax(mx.where(banned, -mx.inf, logits), axis=-1)
        x = mx.where(banned[x], clean, x)
    new = mx.where(write, x.astype(block.dtype), block)
    return apply_block_edits(block, new, is_orig, prompt_len=prompt_len, mask_id=mask_id,
                             delete_id=delete_id, split_id=split_id)
```

## Confidence-drift remasking (CoDR)

CoDR (Wu et al., arXiv 2610.08833, EMNLP; Apache-2.0 code) is a
training-free repair pass for greedy block decoding. After each finished
block it asks whether the tokens committed so far still look right in the
context that now surrounds them:

1. Every commit records the token's confidence at that moment.
2. After the block, `k` probe forwards (`k = 2` by default) each mask one
   stride class of the generated span (`(p − P) % k == i`) and read the
   model's confidence in the original tokens there. Every generated position
   is probed once, including earlier blocks.
3. A token whose commit-time confidence exceeds its probe confidence by
   more than `τ_drift` (default `0`, the best value in the paper's ablation
   over 0–0.30) is remasked, and the remasked positions are refilled with
   the same commit rule (optionally another threshold).

The cost is `k` forwards per block plus the refill steps. The paper
evaluates LLaDA-8B-Instruct and Dream-7B (block length 32) with Fast-dLLM
(`τ = 0.9`) and EB-Sampler, and all forwards see the full canvas without a
KV cache. With a prefix cache, the probes mask positions inside the cached
prefix, so they must run on the full window. The test suite executes this
loop. It follows the reference `generate` step for step, except that
confidences are ranked and thresholded in float32 where the reference uses
float64 for LLaDA. As with `threshold_transfer`, a confidence within one
float32 ulp of the threshold, or a float32 near-tie, can resolve
differently:

<!-- codr-loop -->
```python
import mlx.core as mx

from mlx_arsenal.diffusion import (
    block_ranges,
    drift_probe_masks,
    drift_remask,
    threshold_transfer,
    token_prob,
    token_stats,
)


def decode_codr(model, prompt, *, gen_len, block_len, mask_id, threshold=0.9,
                refill_threshold=None, drift_threshold=0.0, num_partitions=2):
    """Threshold block decoding with a CoDR pass after every block."""
    B, P = prompt.shape
    L = P + gen_len
    x = mx.concatenate([prompt, mx.full((B, gen_len), mask_id, dtype=prompt.dtype)], axis=1)
    positions = mx.arange(L)
    probes = drift_probe_masks(P, L, num_partitions)
    refill_threshold = threshold if refill_threshold is None else refill_threshold
    commit_prob = mx.zeros((B, L))
    forwards = remasked = 0

    def fill(x, commit_prob, candidates, threshold):
        nonlocal forwards
        while True:
            open_ = candidates & (x == mask_id)
            if not mx.any(open_).item():
                return x, commit_prob
            stats = token_stats(model(x), suppress_ids=[mask_id])
            forwards += 1
            commit = threshold_transfer(stats.prob, open_, threshold)
            x = mx.where(commit, stats.x0.astype(x.dtype), x)
            commit_prob = mx.where(commit, stats.prob, commit_prob)

    for start, end in block_ranges(P, gen_len, block_len):
        in_block = (positions >= start) & (positions < end)
        x, commit_prob = fill(x, commit_prob, in_block, threshold)
        probe_prob = mx.zeros((B, L))
        for probe in probes:
            logits = model(mx.where(probe, mask_id, x))
            forwards += 1
            probe_prob = mx.where(probe, token_prob(logits, x, suppress_ids=[mask_id]), probe_prob)
        eligible = mx.broadcast_to((positions >= P) & (positions < end), (B, L))
        remask = drift_remask(commit_prob, probe_prob, eligible, drift_threshold)
        remasked += mx.sum(remask).item()
        x = mx.where(remask, mask_id, x)
        x, commit_prob = fill(x, commit_prob, remask, refill_threshold)
    return x, forwards, remasked
```

The `fill` helper is the reference loop above with the confidences kept.
Pass the same `suppress_ids` to `token_stats` and `token_prob`, so both
confidences use the same softmax. The reference computes LLaDA confidences
over the full vocabulary and stops with an error if the model ever proposes
the mask token. Here the mask id is suppressed instead, which renormalizes
every confidence by the mass the model puts on the mask token. When that
mass is negligible, this changes nothing beyond the float32 caveat above;
otherwise a threshold decision can move.

## Uniform-noise decoding (DiffusionGemma)

DiffusionGemma does not use a mask token. A canvas starts as uniformly
random tokens; at every step the model predicts every position, the
lowest-entropy predictions are accepted under an entropy budget
(`entropy_bound_transfer` over all positions — nothing is frozen, accepted
tokens can change next step), and every other position is re-noised. The
temperature decays linearly with the number of remaining steps and entropy
is measured on the temperature-scaled logits; the output is the last argmax
canvas. The test suite executes this exact block.

<!-- renoise-loop -->
```python
import mlx.core as mx

from mlx_arsenal.diffusion import (
    StableConfidentStopping,
    entropy_bound_transfer,
    linear_temperature,
    renoise,
    token_stats,
    uniform_canvas,
)


def decode_uniform(model, *, batch, canvas_len, vocab_size, num_steps=48, entropy_bound=0.1,
                   t_min=0.4, t_max=0.8, stability_threshold=1, confidence_threshold=0.005):
    """Decode one canvas: accept low-entropy tokens, re-noise the rest."""
    canvas = uniform_canvas((batch, canvas_len), vocab_size)
    stop = StableConfidentStopping(stability_threshold, confidence_threshold)
    everywhere = mx.ones((batch, canvas_len), dtype=mx.bool_)
    done = mx.zeros((batch,), dtype=mx.bool_)  # rows that already stopped
    argmax = canvas
    steps = 0
    for remaining in range(num_steps, 0, -1):
        steps += 1
        z = model(canvas) / linear_temperature(remaining, num_steps, t_min=t_min, t_max=t_max)
        stats = token_stats(z)  # argmax canvas and entropy of softmax(z)
        sample = mx.random.categorical(z.astype(mx.float32)).astype(mx.int32)
        accepted = entropy_bound_transfer(stats.entropy, everywhere, entropy_bound)
        new_canvas = renoise(sample, accepted, uniform_canvas(canvas.shape, vocab_size))
        # finished rows are frozen, as in the reference
        argmax = mx.where(done[:, None], argmax, stats.x0)
        canvas = mx.where(done[:, None], canvas, new_canvas)
        done = done | stop(argmax, stats.entropy)
        if mx.all(done).item():
            break
    return argmax, steps
```

The model call hides DiffusionGemma's self-conditioning (the previous
step's scaled logits are fed back) and its causal encoding of finished
canvases. Draws use the global PRNG in the reference's order (canvas, then
per step the sample and the noise), so a loop seeded like a reference
produces its tokens; the loop draws one extra sample and noise at the last
step, which leaves the output unchanged but not the PRNG state afterwards.
A row stops for good once it meets the criterion, and its argmax and canvas
are frozen while the other rows continue, as in the reference.

## Model coverage

Covered: DiffusionGemma (uniform-noise decoding; self-conditioning and the
encoder cache stay model-side), LLaDA 1.x/1.5, Dream (the caller applies Dream's logit shift),
LLaDA2.0/2.1 (with token editing), SDAR/TraDo, Nemotron-Labs Diffusion
(diffusion mode, with token editing), LLaDA-UI, LLaDA2.2 (substitution
editing, and DELETE / SPLIT edits with `apply_block_edits`).

Not covered by v1:

- **LLaDA2.2 anti-loop resampling and post-edit budget**: caller-side
  state (a set of seen blocks, a step counter); see the InDel section.

## Deviations from the references

- **Confidence in float32.** References disagree: Fast-dLLM uses float64
  (unavailable on the MLX GPU), LLaDA2.x casts logits to float32 (as here),
  and Nemotron-Labs Diffusion softmaxes bfloat16 logits, which creates exact
  confidence ties that `torch.topk` breaks arbitrarily. float32 keeps the
  real ordering; near-ties can resolve differently from a given reference.
- **Ties:** sorting is stable, so equal scores commit the lower position
  first; the forced token of `threshold_transfer` is the first maximal one.
  dInfer forces with `max − 1e-5`, which can commit several near-tied
  tokens; Fast-dLLM and SGLang force exactly one, as here.
- **`factor_transfer`** does not reproduce the reference's off-by-one, which
  commits every candidate when only the last sorted one fails.
- **`suppress_ids`** are removed before the softmax, so `prob` and `entropy`
  are over the remaining vocabulary (dInfer `rm_mask`).
- **Per-row quotas.** Dream averages the per-step quota over the batch;
  every function here works per row.

## Validation on real models (2026-09)

A throwaway bench on an M2 Pro (32 GB) challenged the primitives before
release, with greedy decoding, 3 prompts, 64 generated tokens, and both the
threshold (0.9) and the top-k schedule samplers.

- **End to end against the reference, float32.** Nemotron-Labs-Diffusion-3B
  was run with NVIDIA's PyTorch `generate` (MPS) and with its algorithm
  rebuilt from these primitives on mlx-vlm's MLX forward. The two forwards
  agree to 9e-5 in logits. All 6 runs produce **identical tokens** with
  identical forward counts (up to the EOS where the reference stops).
- **Same forward as mlx-vlm, bfloat16.** Aligning only the caller-side
  plumbing with mlx-vlm's `generate`, the primitives produce identical
  tokens on all 9 runs:
  - Nemotron-3B, with mlx-vlm's bfloat16 confidence passed in as the score;
  - LLaDA2.1-mini 4-bit, with the same prefix cache and `strict=True`.
- **Decision parity on the reference's own bfloat16 logits.** At every
  step of NVIDIA's `generate`, the same logits were fed to `token_stats` and
  the matching rule. Over 227 steps, proposed tokens agree 100 % and
  commits agree on 212. The other 15 are exact ties in the reference's
  bfloat16 confidence, which `torch.topk` breaks arbitrarily.

End-to-end runs across frameworks in bfloat16 did diverge on 1 of 3
prompts for each model. In both cases the cause was forward numerics
flipping a near-tie (0.327 vs 0.326), not the commit rules:

- For Nemotron, the MLX and PyTorch bfloat16 forwards differ by about 0.01
  in probability at that step; in float32 the run matches.
- For LLaDA2.1-mini, the 4-bit MoE forward gives different logits for the
  same tokens depending on how many rows are processed at once. An
  uncached window and a prefix cache therefore disagree; with the same
  cache path the run matches.

### Frontier and prefix-budget rules on LLaDA2.1-mini (2026-12)

`threshold_transfer` commits confident tokens anywhere in the window and
falls back to the most confident one anywhere. *Fast at the Frontier,
Wrong at the Fallback* (Makarov et al., arXiv 2611.20693) traces most
wide-window failures to commits made ahead of still-masked text and to
that fallback. The two position-ordered rules avoid both.

Setup: `mlx-community/LLaDA2.1-mini-4bit` through the mlx-vlm 0.8.5
forward and prefix cache, greedy, the first 80 questions of the paper's
GSM8K subset with its prompt, threshold 0.9 (strict), budget 0.7 nats on
`-log p`, at most 256 generated tokens, decoding stopped once an EOS has no
mask to its left. Block 32 is the model's default; block 256 is a window
eight times wider.

| Block | Rule | Correct / 80 | Forwards per question | Tokens per forward | Fallback steps | Commits ahead of a mask |
|---|---|---|---|---|---|---|
| 32 | `threshold_transfer` | 40 | 69.5 | 3.34 | 43% | 45% |
| 32 | `frontier_transfer` | 42 | 71.5 | 3.28 | 45% | 0% |
| 32 | `prefix_budget_transfer` | 40 | 54.2 | 4.36 | 38% | 0% |
| 256 | `threshold_transfer` | 5 | 279.2 | 1.33 | 81% | 79% |
| 256 | `frontier_transfer` | 25 | 224.9 | 1.39 | 80% | 0% |
| 256 | `prefix_budget_transfer` | 20 | 198.8 | 1.59 | 81% | 0% |

Paired against `threshold_transfer` on the same questions:

| Block | Rule | Gained | Lost |
|---|---|---|---|
| 32 | `frontier_transfer` | 3 | 1 |
| 32 | `prefix_budget_transfer` | 3 | 3 |
| 256 | `frontier_transfer` | 20 | 0 |
| 256 | `prefix_budget_transfer` | 17 | 2 |

Reading:

- At the wide window the threshold rule collapses (5 / 80) and the
  frontier rule recovers a large part of the loss (25 / 80) with fewer
  forwards. This agrees with the paper's direction.
- At the default block the three rules are equally accurate; the prefix
  budget needs 22% fewer forwards.
- The wide window is still worse and slower than the default block for
  every rule on this model: about 80% of the steps are fallbacks that
  commit a single token.

Limits: one model, one task, one threshold and one budget, 80 questions.
The 256-token cap cut off about half of the answers before their
`\boxed{}` at block 32 (37 to 39 of 80), which lowers every absolute
accuracy; the comparison between rules is on equal terms.

### CoDR parity with the reference (2026-10)

The CoDR loop above was run against the official PyTorch `generate`
(commit 4db32cd, LLaDA backbone, Fast-dLLM sampler) on the same toy model.
The two frameworks share the weights, and the mask logit is set to −30 so
that suppressing it changes nothing. Over 36 cases (6 seeds, three
block-length / `k` pairs, `τ_drift ∈ {0, 0.1}`, 24 generated tokens), the
tokens, the forward counts and the remask counts were all identical, with
2,630 remasks exercised. With a context that ignores positions, distinct
contexts can tie exactly. At `τ_drift = 0` the strict comparison is then
decided by rounding, so float32 and float64 runs remask different tokens.
The toy model weights positions to avoid that; a real model can hit the
same ties, in the reference as well. No real-model run was made: the
paper's models (LLaDA-8B, Dream-7B) are not in the local cache.

## Out of scope, and why

- **KV caches** (prefix / dual cache, refresh policies): a training-free
  cache is exact only for block-causal-trained models, and approximate on
  bidirectional ones. That is a model-family property, and cache objects
  would chase each model's plumbing. `block_causal_mask` is the part that
  generalizes. Correcting the positions of cached keys after an insertion or
  a deletion (TideCache) generalizes too: see
  [moving cached keys to new positions](../api/rope.md#moving-cached-keys-to-new-positions).
- **Attention-guided rankings and caches** (ADAS, Flash-dLLM): they need
  attention probabilities, which `mx.fast.scaled_dot_product_attention`
  does not return.
- **Learned routers** (EB-Decode) and model retraining: per-model
  calibration.
- **Adaptive block length** (PACE-dLLM) and verification of inserted spans
  (CARVE): logit-only and cheap, but without public code or independent
  replication yet — watch-list.
- **A `generate()` wrapper**: every model has its own loop (see above).

## References

- Fast-dLLM: <https://github.com/NVlabs/Fast-dLLM> (`v1/llada/generate.py`)
- LLaDA: <https://github.com/ML-GSAI/LLaDA>
- dInfer: <https://github.com/inclusionAI/dInfer>
- SGLang dLLM: <https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/dllm>
- EB-Sampler: <https://arxiv.org/abs/2505.24857>
- Fast at the Frontier: <https://arxiv.org/abs/2611.20693>, code <https://github.com/rmakarovv/fast-at-the-frontier> (MIT)
- SGLang PrefixBudget: <https://github.com/sgl-project/sglang/pull/55181>
- CoDR: <https://arxiv.org/abs/2610.08833>, code <https://github.com/YueWu0301/CoDR> (Apache-2.0)
- TideCache: <https://arxiv.org/abs/2612.26137>
- mlx-vlm diffusion engine: <https://github.com/Blaizzy/mlx-vlm>

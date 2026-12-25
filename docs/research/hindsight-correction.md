# Hindsight correction for skipped steps (HINT)

Research notes on HINT and the part `mlx-arsenal` exposes. This page
documents a pattern; it does not open an ADR. It extends the
[SeaCache](seacache.md) and [SoftCache](softcache.md) notes.

## The idea

*HINT* (arXiv 2612.02624v3; no reference code or licence was found, so the
function below is written from the equations of the paper).

A step-skipping sampler evaluates the model at `sigma_a`, reuses that
velocity `m_a` over one or more skipped steps, and evaluates again at
`sigma_b`, at the state it reached:

```
x_b⁻ = x_a + (sigma_b − sigma_a) · m_a
```

The second evaluation `m_b` is paid for anyway. HINT uses it to redo the
skipped interval after the fact, replaying each skipped step with a
velocity interpolated between `m_a` and `m_b`. For midpoint replay weights
the replay collapses, for any step spacing, to the trapezoid rule:

```
x_b⁺ = x_a + ½ (sigma_b − sigma_a) · (m_a + m_b)
```

A guard withholds the correction when it moves the state too far:
`‖x_b⁺ − x_b⁻‖₁ > 0.1 · ‖x_b⁻‖₁`.

Two observations frame the measurement below:

- Reusing the model output over skipped flow-matching Euler steps is one
  Euler step on the coarse grid of computed sigmas.
- HINT on top of it is then Heun's predictor-corrector with the corrector
  evaluation reused as the next predictor, so it costs no extra model call.
  `m_b` is taken at the uncorrected `x_b⁻`, not at `x_b⁺`.

## What `mlx-arsenal` ships

| API | Role |
|---|---|
| `hindsight_correct(x_a, x_b, m_a, m_b, sigma_a, sigma_b, *, weight=0.5, guard=0.1)` | Corrected state `x_b⁺`; the guard is applied per sample, in float32 |
| `hindsight_node_weight(sigmas)` | Replay weight for caches that interpolate at the nodes instead of the midpoints (`(n − 1) / (2n)` on a uniform grid) |

The caller keeps `x_a` and `m_a` from the last computed step and decides
when to skip; there is no controller. With CFG, pass the guided velocity.

## The same correction in RACE and DuoCache

Two later papers correct a skipped interval with the node weight:

- *RACE* (arXiv 2612.21869, Eq. 12), "refresh-anchored integral correction":
  `x_b + Σ_j Δ_j β_j · (m_b − f_b)`, with `β_j = (sigma_j − sigma_a) / h`,
  `h = sigma_b − sigma_a`, and `f_b` the output the cache would have used at
  `b`.
- *DuoCache* (arXiv 2612.19733, Eq. 7), the Euler case of DuoFix:
  `x_b + (h² − Σ_j Δ_j²) / (2h) · (m_b − m_a)`.

Both are this call, where `sigmas` holds every node from `sigma_a` to
`sigma_b`:

```python
x_b = hindsight_correct(
    x_a, x_b, m_a, m_b, sigmas[0], sigmas[-1],
    weight=hindsight_node_weight(sigmas), guard=None,
)
```

Checked on random tensors and uneven steps, MLX 0.33.0: the largest absolute
difference is 2.4e-7, for plain reuse (both papers) and for a forecast linear
in sigma (RACE). Two conditions:

- `guard=None`, because neither formula has a guard.
- The skipped steps used `m_a`, or a forecast linear in sigma that starts at
  `m_a`. RACE's own forecast follows the state instead of sigma. There the
  two differ beyond rounding, and RACE's formula has to be applied to `x_b`
  as written.

The default stays `weight=0.5`. On a toy ODE neither weight won everywhere:
the better one changed with the skip length and with the reference (Euler at
every step, or the exact solution). The two have not been compared on a real
model.

## Measurement on ERNIE-Image

ERNIE-Image SFT (q8), 512², shift 4, CFG 5, seed 7, two prompts, M2 Pro,
MLX 0.32.5. State in float32, model evaluated in bf16. Skips are periodic
(one model call every `k` steps of the 50-step grid).

### One skipped interval

From six states of the Euler 50-step trajectory, each method crosses one
interval of `k` grid steps. The reference is Heun with two substeps per
grid step from the same state. Error is
`‖x − x_ref‖₂ / ‖x_ref − x_a‖₂`. AB2 is Adams-Bashforth 2 on the coarse
grid, using the velocity one interval back; "every step" is Euler without
skipping (`k` model calls instead of one).

Median over the six states (range in brackets):

| Prompt | k | Reuse | HINT | AB2 | Every step | HINT / reuse |
|---|---|---|---|---|---|---|
| fox | 2 | 0.144 | 0.083 | 0.220 | 0.075 | 0.59 [0.46, 0.71] |
| fox | 4 | 0.190 | 0.106 | 0.311 | 0.053 | 0.56 [0.48, 0.94] |
| market | 2 | 0.148 | 0.079 | 0.209 | 0.077 | 0.58 [0.48, 0.73] |
| market | 4 | 0.204 | 0.121 | 0.327 | 0.058 | 0.59 [0.56, 0.69] |

The correction lowered the one-interval error at all 24 points, by about
40% in the median. At `k = 2` it is close to Euler computed at every step.
AB2 was worse than plain reuse at all 24 points. The reference is itself
approximate: Euler at every step is 4–22% away from it.

### Full sampling at matched model calls

Relative L2 distance of the final latent to Euler 100 steps, and to Euler
50 steps. "Own grid" arms are plain samplers on a shift-4 grid of their
own with the same number of model calls.

| Prompt | Calls | Reference | Reuse | HINT | AB2 | Euler own grid | Heun own grid |
|---|---|---|---|---|---|---|---|
| fox | 25 | Euler 100 | 0.70 | 0.28 | 0.27 | 0.70 | 0.81 |
| fox | 17 | Euler 100 | 0.81 | 0.84 | 0.83 | 0.81 | 0.83 |
| fox | 13 | Euler 100 | 0.82 | 0.85 | 0.87 | 0.82 | 0.85 |
| market | 25 | Euler 50 | 0.33 | 0.34 | 0.41 | 0.33 | 0.49 |
| market | 17 | Euler 50 | 0.50 | 0.50 | 0.48 | 0.50 | 0.58 |
| market | 13 | Euler 50 | 0.64 | 0.61 | 0.62 | 0.58 | 0.74 |

Euler 50 is 0.49 (fox) and 0.82 (market) away from Euler 100, so Euler
100 is not a converged reference: at CFG 5 a small solver difference sends
the sample to a different image. For the market prompt every arm is about
0.8 from Euler 100, so the table uses Euler 50 there, which favours
first-order arms.

Reading:

- One clear end-to-end gain (fox, 25 calls), and AB2 matches it there.
- Elsewhere the arms are within the spread caused by the chaotic endpoint.
- The guard never tripped in six runs: the correction moved the state by
  0.2–7.1% in L1, the largest values on the last corrected interval.

## Conclusion

The local claim of the paper holds on ERNIE-Image: the correction removes
about 40% of the error of a skipped interval at no extra model call, where
a multistep extrapolation (AB2) adds error. An end-to-end gain is not
established: with one seed and no converged reference, only one of six
configurations shows it.

Not measured: adaptive skip decisions (SeaCache), forecasting caches with
`hindsight_node_weight`, other seeds, decoded-image metrics, other models.

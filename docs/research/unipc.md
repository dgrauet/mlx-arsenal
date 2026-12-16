# UniPC multistep solver

Research notes on the UniPC solver `mlx-arsenal` exposes. This page
documents a pattern; it does not open an ADR. It follows the
[hindsight correction](hindsight-correction.md) note, which left the
end-to-end comparison of second-order steps open.

## The idea

*UniPC: A Unified Predictor-Corrector Framework for Fast Sampling of
Diffusion Models* (Zhao et al., arXiv 2302.04867). Behaviour is matched to
diffusers `UniPCMultistepScheduler` (Apache-2.0), data-prediction `B(h)`
variant.

The solver integrates in log-SNR, `lambda = log(alpha / sigma)`, on
predictions of the clean sample `x0`, with
`x = alpha * x0 + sigma * noise`. Each step:

- **corrects** the current sample with the prediction just made on it
  (UniC), which costs no model call;
- **predicts** the next sample from the last `order` predictions (UniP).

Every update is linear in the sample and the stored predictions, so the
whole method reduces to a few scalar weights per step.

## What `mlx-arsenal` ships

| API | Role |
|---|---|
| `unipc_weights(alpha_t, sigma_t, alphas_hist, sigmas_hist, *, corrector=False, solver_type="bh2")` | Stateless weights `(w_x, w_hist, w_t)` of one predictor or corrector update |
| `UniPCMultistepScheduler(alphas, sigmas, *, order=2, solver_type="bh2", lower_order_final=True, disable_corrector=())` | History and order handling on a caller-supplied grid; `from_flow_sigmas(sigmas)` for flow matching |
| `x0_from_model_output(model_output, sample, alpha, sigma, *, prediction_type)` | `"flow"`, `"v_prediction"`, `"epsilon"` or `"sample"` to `x0` |

The grid is the caller's: `get_sampling_sigmas` for flow matching,
`sqrt(alphas_cumprod)` and `sqrt(1 - alphas_cumprod)` for a
variance-preserving schedule. Not included: beta schedules, Karras or
exponential sigmas, dynamic thresholding, dynamic shifting, noise-prediction
updates.

Differences from diffusers:

- A final step to `sigma = 0` returns `alpha_t * x0` for both solver
  types. Diffusers returns NaN there with `bh1`.
- A grid that starts at pure noise (`alpha = 0`, flow matching at
  `sigma = 1`) is handled as the infinite-step limit: a first-order
  predictor, a corrector that averages the two predictions, and that node
  left out of later higher-order stencils.

## Parity with diffusers

`tests/data/unipc_golden.npz` holds float64 trajectories from diffusers
0.37.1 on a toy model for six configurations: flow matching order 2
`bh2` (Matrix-Game-3), v-prediction with zero-terminal-SNR betas order 2
`bh2` (Hunyuan3D paint), flow order 3 `bh1` with a disabled corrector,
flow order 3 `bh2`, epsilon order 3 with and without
`lower_order_final`. The float32 MLX trajectories stay within about `1e-6`
relative of them at every step (test tolerance `1e-5`).

On `dx/dsigma = -x` the measured convergence orders are 1 and 2 for the
order-1 predictor without and with the corrector, and 2 and 3 for order 2.

The file was generated with:

```python
"""Generate UniPC reference trajectories with diffusers (run in a venv that has diffusers + torch).

Usage: python gen_golden.py <out.npz>
The toy model is model(x, i) = 0.3 * cos(i) * x + 0.1 * sin(i + arange(x.size)).
"""
import sys
import numpy as np
import torch
import diffusers
from diffusers import UniPCMultistepScheduler

CONFIGS = {
    "flow_o2_bh2": dict(steps=8, kw=dict(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=5.0, solver_order=2)),
    "vpred_o2_bh2": dict(steps=8, kw=dict(prediction_type="v_prediction", beta_start=0.00085, beta_end=0.012,
                                          beta_schedule="scaled_linear", rescale_betas_zero_snr=True,
                                          timestep_spacing="trailing", solver_order=2)),
    "flow_o3_bh1": dict(steps=8, kw=dict(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=3.0,
                                         solver_order=3, solver_type="bh1", disable_corrector=[2],
                                         lower_order_final=False, final_sigmas_type="sigma_min")),
    "flow_o3_bh2": dict(steps=7, kw=dict(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=2.0, solver_order=3)),
    "eps_o3_lower": dict(steps=6, kw=dict(prediction_type="epsilon", solver_order=3, final_sigmas_type="sigma_min")),
    "eps_o3_nolower": dict(steps=6, kw=dict(prediction_type="epsilon", solver_order=3, lower_order_final=False,
                                            final_sigmas_type="sigma_min")),
}

def toy(x, i):
    return 0.3 * np.cos(i) * x + 0.1 * np.sin(i + np.arange(x.size, dtype=np.float64)).reshape(x.shape)

out = {"diffusers_version": np.array(diffusers.__version__)}
x_init = np.random.default_rng(0).standard_normal((2, 3, 4))
out["x_init"] = x_init
for name, cfg in CONFIGS.items():
    s = UniPCMultistepScheduler(**cfg["kw"])
    s.set_timesteps(cfg["steps"])
    a, sg = zip(*[s._sigma_to_alpha_sigma_t(v) for v in s.sigmas.double()])
    out[f"{name}/alphas"] = np.array([float(v) for v in a]); out[f"{name}/sigmas"] = np.array([float(v) for v in sg])
    x = torch.tensor(x_init, dtype=torch.float64); traj = []
    for i, t in enumerate(s.timesteps):
        m = torch.tensor(toy(x.numpy(), i), dtype=torch.float64)
        x = s.step(m, t, x).prev_sample
        traj.append(x.numpy().copy())
    out[f"{name}/traj"] = np.stack(traj)
    print(name, out[f"{name}/alphas"][[0, -1]], out[f"{name}/sigmas"][[0, -1]], np.abs(traj[-1]).max(), np.isfinite(traj[-1]).all())
np.savez_compressed(sys.argv[1], **out)
```

## Measurement on ERNIE-Image

ERNIE-Image SFT (q8), 512², shift 4, CFG 5, seed 7, two prompts, M2 Pro,
MLX 0.32.5 for the solver code. State in float32, model evaluated in bf16.
Every arm runs on its own shift-4 grid with the stated number of model
calls. HINT is `hindsight_correct` applied at every step (Heun with the
corrector evaluation reused).

Two candidate references were computed: Heun with 100 steps (199 model
calls) and UniPC order 3 with 100 steps. Relative L2 distance between
final latents:

| Prompt | UniPC-3 100 vs Heun 100 | Euler 100 vs Heun 100 |
|---|---|---|
| fox | 0.52 | 0.25 |
| market | 0.26 | 0.55 |

The two references do not agree, so **there is no converged reference**:
at CFG 5 the final latent still depends on the solver after 100 to 199
model calls. Distances of the arms to Heun 100 / to UniPC-3 100:

| Prompt | Calls | Euler | Heun | HINT | UniPC-2 | UniPC-3 |
|---|---|---|---|---|---|---|
| fox | 13 | 0.81 / 0.80 | 0.84 / 0.83 | 0.86 / 0.84 | 0.85 / 0.83 | 0.86 / 0.83 |
| fox | 25 | 0.70 / 0.59 | 0.81 / 0.79 | 0.29 / 0.56 | 0.53 / 0.38 | 0.55 / 0.30 |
| fox | 50 | 0.52 / 0.68 | 0.34 / 0.56 | 0.29 / 0.50 | 0.27 / 0.49 | 0.56 / 0.34 |
| market | 13 | 0.81 / 0.82 | 0.82 / 0.83 | 0.85 / 0.86 | 0.86 / 0.87 | 0.86 / 0.87 |
| market | 25 | 0.84 / 0.84 | 0.88 / 0.89 | 0.87 / 0.88 | 0.88 / 0.88 | 0.87 / 0.89 |
| market | 50 | 0.85 / 0.86 | 0.87 / 0.87 | 0.84 / 0.85 | 0.78 / 0.78 | 0.79 / 0.79 |

Reading:

- For the market prompt every arm is about 0.8 from both references: the
  metric does not separate the solvers.
- For the fox prompt the ranking depends on the reference: UniPC-3 is
  closest to the UniPC reference, HINT and Heun to the Heun one.
- At 13 calls no arm is close to anything.

## Conclusion

The solver is shipped on parity grounds: it reproduces diffusers and
replaces two per-port copies. The ERNIE-Image measurement neither supports
nor contradicts a quality gain over Euler. Final-latent distance to a
long run is not a usable solver metric on this model at CFG 5; the
one-interval error used in the hindsight-correction note, a lower guidance
scale, or a metric on decoded images would be needed.

# AGENTS.md

Project guidance for coding agents working in this repo.

## What this is

`mlx-arsenal` is a library of mid-level building blocks for [Apple MLX](https://github.com/ml-explore/mlx) — the missing layer between `mlx.nn` and full model implementations. Modules cover diffusion primitives, spatial ops, attention masks, MoE routing, channel-layout conversion, weight loading, rasterization, and tiling.

When porting PyTorch models to MLX, prefer functions from `mlx_arsenal.*` over hand-rolling.

## Scope (doctrine)

- **Model-agnostic.** The library serves many families (image/video diffusion,
  transformers, dLLMs, audio, 3D). Frame a primitive by its pattern (cache-then-reuse,
  forecast-then-verify, sparse-attention archetype), never by one target model; use
  abstract axes (`step_index`, `num_steps`) when several iterative paradigms share it.
- **The caller orchestrates.** Ship pieces, not end-to-end wrappers: no `*Runner`, no
  composite controllers. Extract an orchestrator only once two mature ports write the
  same loop.
- **No per-model calibration tooling** (layer ablation, threshold search, calibration
  datasets): the library ships the mechanism, the caller owns the tuning.
- **ADRs are for substance.** A batch of thin primitives (mostly glue, hard parts on the
  caller side) gets one opinionated module plus a `docs/research/` note, not a multi-PR
  ADR roadmap.
- **Public repo.** Code adapted from another project needs a compatible license and an
  attribution in the module docstring (see `diffusion/softcache.py`, `diffusion/unipc.py`).

## Layout

- `src/mlx_arsenal/` — `src/` package layout (migrated from flat layout in a106fa0). Submodules: `attention`, `conv`, `diffusion`, `encoding`, `ffn`, `layout`, `loader`, `modulation`, `moe`, `norm`, `rasterize`, `rope`, `spatial`, `streaming`, `tiling`.
- `tests/` — pytest tests, one file per submodule (`test_<module>.py`).
- `docs/` — design notes and ADRs.

## Conventions

- **Tensor layout:** channels-last (NHWC / NDHWC) by default — MLX-native. Conversion helpers live in `mlx_arsenal.layout`.
- **Dim names in code:** uppercase single-letters (`B`, `C`, `H`, `W`, `T`, `D`, `L`) are idiomatic — `ruff` rule `N806` is disabled for this reason.
- **Reductions in float32:** cast caller-dtype tensors to `float32` before `sum` / `mean` / `logsumexp`. On MLX 0.33, bf16 axis reductions saturate past ~2^19 elements per row (a mean of 3.0 comes out as 0.5), fp16 ones overflow past 65504, and even whole-tensor bf16 results are rounded to 8 mantissa bits. MLX leaves this cast to the caller (ml-explore/mlx#4939, declined), so the rule is permanent.
- **Type hints:** required (`PYTHON_QU003` strict mode via `ty`). Use `T | None` not `Optional[T]`. Prefer `from collections.abc` for `Callable`, `Sequence`, etc.
- **Commits:** [Conventional Commits](https://www.conventionalcommits.org/) — enforced by `commitlint` (config-conventional / Angular) in CI. Allowed types: `build`, `chore`, `ci`, `docs`, `feat`, `fix`, `perf`, `refactor`, `revert`, `style`, `test`. Release commits are emitted by release-please as `chore(main): release X.Y.Z` (special-cased in `commitlint.config.cjs`) — never write them by hand.
- **Versioning:** SemVer 2.0.0. Releases are cut via `release-please`.

## Workflow

- Install dev: `uv sync --extra dev`, then run everything through `uv run` (a global
  `pytest` picks up another MLX and reports phantom failures).
- Gate, all of it before every push (CI runs each as a separate step):
  `uv run ruff check src tests`, `uv run ruff format --check src tests`, `uv run ty check`,
  `uv run pytest tests/`, `uv lock --check`; plus `mkdocs build --strict` when `docs/`
  changes.
- **ty on the whole matrix.** CI type-checks on Python 3.11 and 3.12, which can resolve
  different numpy versions whose stubs disagree with mlx's; with `unused-ignore-comment`
  as an error, a `ty: ignore` can fail in either direction. Run ty in a 3.11 and a 3.12
  env; for third-party stub mismatches prefer an `Any` shim (`src/mlx_arsenal/_typing.py`)
  over scattered ignores.
- **Tests stay in ty scope**: never exclude `tests/**`; fix at the line (`assert x is not None`,
  `cast(...)`, targeted `# ty: ignore[<rule>]`).
- `uv run` may rewrite `uv.lock`: check `git status` before committing. Dependabot bumps
  edit `pyproject.toml` only: run `uv lock` on its branch after merging `origin/main`.
- After a layout change, grep every config file (`.pre-commit-config.yaml`, `pyproject.toml`,
  `mkdocs.yml`, workflows) for the old path: the `src/` move left a pre-commit hook silently
  skipping every source file for two months.
- Pre-commit hooks are wired up — install with `pre-commit install`.

## Evidence for a new primitive

- **Mutation check** on each new test (break the code, see it fail). Clear `__pycache__`
  between mutate/restore runs: a same-size edit within the same second reuses stale
  bytecode.
- **Benchmarks against a converged reference**, at matched NFE or density; count how often
  the feature actually triggers; for step-skipping samplers add the control "plain solver
  on the steps the method computed" (it explained SoftCache's gain on ERNIE).
- Report negative and neutral results in the `docs/research/` note instead of dropping them.

## MLX pitfalls

- `put_along_axis` has no int64/uint64 GPU kernel: scatter in int32.
- A slice is a view that pins its parent buffer: `mx.contiguous` to release it.
- Memory tests need `gc.collect()` and must drop lazy outputs (their graph keeps inputs alive).
- `mx.fast.scaled_dot_product_attention` gives NaN or a finite nonzero value for a fully
  masked row on some paths (MLX 0.33.0, head dim 64 / 80 / 128 with more than 8 query rows):
  zero those rows explicitly. A fix was declined upstream (ml-explore/mlx#5216), so the
  zeroing stays.

## Governance

Repo follows [Intendant](https://github.com/dgrauet/intendant) governance (`.intendant.toml`, advisory mode). Run `intendant audit` (or via the MCP server) before merging structural changes.

## Related skills

- `mlx-porting` — for translating PyTorch / CUDA diffusion / transformer code to MLX. Always invoke when working on a port.

## CI and the macOS runner budget

GitHub's macOS runners are scarce (jobs can queue for hours), so the macOS jobs in
`.github/workflows/ci.yml` are a final check, not the development loop: run the full
local gate before pushing and push a pull request once it is ready, not every commit.
They run on pull requests that change code or `docs/research/` (newest Python only), and
with the full matrix on release PRs, weekly and on demand (`gh workflow run CI`); they are
skipped on draft PRs, changes to other docs and pushes to `main`. `docs/research/` counts
because tests execute the recipes written in these notes: a test that reads another doc
needs its path in `TESTED_DOCS` (`ci.yml`). Branch protection requires the `tests passed`
gate, not the per-version checks. Policy: `.github/scripts/ci-plan.sh`.

The repository owner can replace the macOS jobs of a pull request by a local run: when the
head commit carries a successful `local/macos (<python>)` status from the owner's account
for every Python version of the matrix, the plan job skips them. The status is tied to the
commit, so each new push needs a new run. Contributors have nothing to do: without the
status, the macOS jobs run as usual. The weekly run always uses GitHub's runners.

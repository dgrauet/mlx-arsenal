"""Tests for diffusion primitives."""

import math
from typing import cast

import mlx.core as mx
import pytest

from mlx_arsenal._typing import item_float, item_int
from mlx_arsenal.diffusion import (
    DDIMScheduler,
    FlowMatchEulerDiscreteScheduler,
    TimestepEmbedding,
    classifier_free_guidance,
    dynamic_shift_schedule,
    euler_step,
    get_sampling_sigmas,
    get_timestep_embedding,
)


class TestTimestepEmbedding:
    def test_shape_even(self):
        t = mx.array([0.0, 250.0, 500.0, 999.0])
        out = get_timestep_embedding(t, embedding_dim=64)
        assert out.shape == (4, 64)

    def test_shape_odd_pads(self):
        t = mx.array([1.0])
        out = get_timestep_embedding(t, embedding_dim=7)
        assert out.shape == (1, 7)
        # Last column is the pad (always 0)
        assert out[0, -1].item() == pytest.approx(0.0)

    def test_flip_sin_to_cos(self):
        t = mx.array([10.0])
        a = get_timestep_embedding(t, embedding_dim=16, flip_sin_to_cos=True)
        b = get_timestep_embedding(t, embedding_dim=16, flip_sin_to_cos=False)
        # Swapping the halves reproduces the other ordering.
        swapped = mx.concatenate([b[:, 8:], b[:, :8]], axis=-1)
        assert mx.allclose(a, swapped, atol=1e-5).item()

    def test_zero_timestep_matches_cos_zero_sin_zero(self):
        # At t=0, embedding should be [1,1,...,0,0,...] (cos, sin) with flip.
        t = mx.array([0.0])
        out = get_timestep_embedding(t, embedding_dim=8, flip_sin_to_cos=True)
        # First half = cos(0) = 1, second half = sin(0) = 0
        assert mx.allclose(out[0, :4], mx.ones(4)).item()
        assert mx.allclose(out[0, 4:], mx.zeros(4), atol=1e-6).item()

    def test_mlp_shape(self):
        embed = TimestepEmbedding(in_channels=64, time_embed_dim=256)
        sample = mx.random.normal((2, 64))
        out = embed(sample)
        assert out.shape == (2, 256)


class TestGetSamplingSigmas:
    def test_endpoints_and_length(self):
        sigmas = get_sampling_sigmas(num_steps=8)
        assert len(sigmas) == 9
        assert sigmas[0] == pytest.approx(1.0)
        assert sigmas[-1] == pytest.approx(0.0)

    def test_monotonic_descending(self):
        sigmas = get_sampling_sigmas(num_steps=16)
        for a, b in zip(sigmas[:-1], sigmas[1:]):
            assert a >= b

    def test_shift_compresses_high_noise(self):
        unshifted = get_sampling_sigmas(num_steps=8, shift=1.0)
        shifted = get_sampling_sigmas(num_steps=8, shift=3.0)
        # shift>1 keeps interior sigmas closer to 1 (slower denoising at high noise)
        assert shifted[4] > unshifted[4]
        # Endpoints preserved
        assert shifted[0] == pytest.approx(1.0)
        assert shifted[-1] == pytest.approx(0.0)


class TestDynamicShiftSchedule:
    def test_length_and_terminal(self):
        sigmas = dynamic_shift_schedule(num_steps=10, num_tokens=4096)
        assert len(sigmas) == 11
        assert sigmas[-1] == pytest.approx(0.0)

    def test_monotonic(self):
        sigmas = dynamic_shift_schedule(num_steps=12, num_tokens=2048)
        for a, b in zip(sigmas[:-1], sigmas[1:]):
            assert a >= b

    def test_stretch_hits_terminal(self):
        sigmas = dynamic_shift_schedule(num_steps=6, num_tokens=4096, stretch=True, terminal=0.1)
        # After stretching, the last non-zero sigma equals 1 - terminal = 0.9
        non_zero = [s for s in sigmas if s != 0.0]
        assert non_zero[-1] == pytest.approx(0.1, abs=1e-6)

    def test_no_stretch_preserves_endpoints(self):
        sigmas = dynamic_shift_schedule(num_steps=6, num_tokens=4096, stretch=False)
        assert sigmas[0] == pytest.approx(1.0)
        assert sigmas[-1] == pytest.approx(0.0)


class TestFlowMatchEulerDiscreteScheduler:
    def test_set_timesteps_shapes(self):
        sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
        sched.set_timesteps(num_inference_steps=25)
        assert sched.sigmas is not None and sched.timesteps is not None
        assert sched.sigmas.shape == (26,)
        assert sched.timesteps.shape == (25,)

    def test_step_without_setup_raises(self):
        sched = FlowMatchEulerDiscreteScheduler()
        with pytest.raises(RuntimeError):
            sched.step(mx.zeros((1, 4)), mx.array([0.0]), mx.zeros((1, 4)))

    def test_add_noise_interpolates(self):
        sched = FlowMatchEulerDiscreteScheduler()
        original = mx.ones((2, 4))
        noise = mx.zeros((2, 4))
        # sigma=0 → pure original
        out = sched.add_noise(original, noise, mx.array(0.0))
        assert mx.allclose(out, original).item()
        # sigma=1 → pure noise
        out = sched.add_noise(original, noise, mx.array(1.0))
        assert mx.allclose(out, noise).item()

    def test_step_advances_index_and_moves_sample(self):
        sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
        sched.set_timesteps(num_inference_steps=4)
        sample = mx.zeros((1, 4))
        velocity = mx.ones((1, 4))
        assert sched.timesteps is not None
        out = sched.step(velocity, sched.timesteps[0], sample)
        assert sched._step_index == 1
        # sigma_next < sigma for the descending (diffusers) schedule, so the
        # update with a positive velocity is negative.
        assert (out < sample).all().item()

    def test_custom_sigmas_accepted(self):
        sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
        sched.set_timesteps(num_inference_steps=3, sigmas=[0.9, 0.5, 0.1])
        # 3 sigmas + terminal 0.0 = 4
        assert sched.sigmas is not None
        assert sched.sigmas.shape == (4,)
        assert sched.sigmas[-1].item() == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "sigmas",
        [
            [0.0, 0.25, 0.5, 0.75],  # ascending: the appended 0.0 would step backwards
            [0.9, 0.5, 0.6, 0.1],  # not monotonic
            [0.9, 0.5, 0.5, 0.1],  # repeated interior value: a zero-length step
        ],
    )
    def test_custom_sigmas_not_heading_to_terminal_raise(self, sigmas):
        sched = FlowMatchEulerDiscreteScheduler()
        with pytest.raises(ValueError, match="terminal"):
            sched.set_timesteps(num_inference_steps=len(sigmas), sigmas=sigmas)

    def test_rejected_sigmas_leave_previous_schedule_intact(self):
        sched = FlowMatchEulerDiscreteScheduler()
        sched.set_timesteps(num_inference_steps=3, sigmas=[0.9, 0.5, 0.1])
        assert sched.sigmas is not None
        before = sched.sigmas.tolist()
        with pytest.raises(ValueError):
            sched.set_timesteps(num_inference_steps=3, sigmas=[0.1, 0.5, 0.9])
        assert sched.sigmas.tolist() == before
        assert sched.num_inference_steps == 3

    def test_custom_sigmas_may_end_on_terminal(self):
        # get_sampling_sigmas() already includes the terminal 0.0.
        sched = FlowMatchEulerDiscreteScheduler()
        sched.set_timesteps(num_inference_steps=4, sigmas=get_sampling_sigmas(num_steps=4))
        assert sched.sigmas is not None
        assert sched.sigmas[-2:].tolist() == [0.0, 0.0]

    def test_terminal_one_runs_ascending_schedule(self):
        # Reversed convention (sigma 0 = noise, 1 = data, velocity = x1 - x0).
        sched = FlowMatchEulerDiscreteScheduler()
        sched.set_timesteps(num_inference_steps=4, sigmas=[0.0, 0.25, 0.5, 0.75], terminal=1.0)
        assert sched.sigmas is not None
        assert sched.sigmas.tolist() == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0])
        x0 = mx.full((1, 4), -2.0)
        x1 = mx.full((1, 4), 3.0)
        sample = x0
        assert sched.timesteps is not None
        for t in sched.timesteps:
            sample = sched.step(x1 - x0, t, sample)
        assert mx.allclose(sample, x1, atol=1e-5).item()

    def test_terminal_one_rejects_descending_sigmas(self):
        sched = FlowMatchEulerDiscreteScheduler()
        with pytest.raises(ValueError, match="terminal"):
            sched.set_timesteps(num_inference_steps=3, sigmas=[0.9, 0.5, 0.1], terminal=1.0)

    def test_terminal_one_with_default_schedule_raises(self):
        # The generated schedule descends, so it cannot reach terminal=1.0.
        sched = FlowMatchEulerDiscreteScheduler()
        with pytest.raises(ValueError, match="terminal"):
            sched.set_timesteps(num_inference_steps=4, terminal=1.0)


class TestEulerStep:
    def test_sigma_zero_returns_x0(self):
        x = mx.random.normal((1, 8))
        x0 = mx.random.normal((1, 8))
        out = euler_step(x, x0, sigma=0.0, sigma_next=0.0)
        assert mx.allclose(out, x0).item()

    def test_identity_when_sigma_equals_sigma_next(self):
        x = mx.random.normal((1, 8))
        x0 = mx.random.normal((1, 8))
        out = euler_step(x, x0, sigma=0.5, sigma_next=0.5)
        assert mx.allclose(out, x).item()

    def test_full_denoise_step_reaches_x0(self):
        # One step from sigma to 0 should land exactly on x0 (up to fp).
        x = mx.array([[2.0, 4.0]])
        x0 = mx.array([[1.0, 2.0]])
        out = euler_step(x, x0, sigma=1.0, sigma_next=0.0)
        assert mx.allclose(out, x0, atol=1e-5).item()

    def test_partial_step_is_linear_interpolation(self):
        x = mx.array([[2.0]])
        x0 = mx.array([[0.0]])
        out = euler_step(x, x0, sigma=1.0, sigma_next=0.5)
        # d = (x - x0) / sigma = 2 ; out = x + (0.5 - 1) * 2 = 1
        assert out[0, 0].item() == pytest.approx(1.0, abs=1e-5)


class TestClassifierFreeGuidance:
    def test_scale_one_returns_cond(self):
        cond = mx.random.normal((2, 8))
        uncond = mx.random.normal((2, 8))
        out = classifier_free_guidance(cond, uncond, scale=1.0)
        assert mx.allclose(out, cond, atol=1e-5).item()

    def test_scale_zero_returns_uncond(self):
        cond = mx.random.normal((2, 8))
        uncond = mx.random.normal((2, 8))
        out = classifier_free_guidance(cond, uncond, scale=0.0)
        assert mx.allclose(out, uncond, atol=1e-5).item()

    def test_amplifies_conditioning(self):
        cond = mx.array([[2.0]])
        uncond = mx.array([[0.0]])
        out = classifier_free_guidance(cond, uncond, scale=3.0)
        # 0 + 3 * (2 - 0) = 6
        assert out[0, 0].item() == pytest.approx(6.0)


class TestDiffusionIntegration:
    def test_full_denoise_roundtrip_identity(self):
        """With a perfect x0-predictor (returns x0 directly), the Euler loop
        should converge to x0 regardless of schedule."""
        x0_true = mx.array([[1.0, -1.0, 0.5]])
        sigmas = get_sampling_sigmas(num_steps=4)
        # Start from pure noise interpolation at sigma[0]=1
        x = mx.random.normal(x0_true.shape) * sigmas[0] + x0_true * (1.0 - sigmas[0])
        for s, s_next in zip(sigmas[:-1], sigmas[1:]):
            x = euler_step(x, x0_true, s, s_next)
        assert mx.allclose(x, x0_true, atol=1e-4).item()

    def test_sigmas_pair_count_matches_steps(self):
        num_steps = 7
        sigmas = get_sampling_sigmas(num_steps=num_steps)
        pairs = list(zip(sigmas[:-1], sigmas[1:]))
        assert len(pairs) == num_steps

    def test_timestep_embedding_then_mlp(self):
        t = mx.array([0.0, 500.0, 999.0])
        sin_emb = get_timestep_embedding(t, embedding_dim=32)
        embed = TimestepEmbedding(in_channels=32, time_embed_dim=128)
        out = embed(sin_emb)
        assert out.shape == (3, 128)
        # Non-trivial: different timesteps produce different embeddings
        assert not mx.allclose(out[0], out[1]).item()


def test_no_extraneous_nan_from_shift_endpoints():
    """Endpoints 0.0 must stay finite regardless of shift values."""
    for shift in (1.0, 3.0, 7.0):
        sigmas = get_sampling_sigmas(num_steps=8, shift=shift)
        for s in sigmas:
            assert not math.isnan(s) and math.isfinite(s)


class TestDDIMScheduler:
    def test_default_init_succeeds(self):
        sched = DDIMScheduler()
        assert sched.alphas_cumprod.shape == (1000,)
        assert sched.timesteps.shape == (50,)

    def test_set_timesteps_changes_schedule_length(self):
        sched = DDIMScheduler(num_inference_steps=10)
        assert sched.timesteps.shape == (10,)
        sched.set_timesteps(25)
        assert sched.timesteps.shape == (25,)

    def test_trailing_timesteps_are_descending(self):
        sched = DDIMScheduler(num_inference_steps=8, timestep_spacing="trailing")
        ts = cast(list[int], sched.timesteps.tolist())
        assert ts == sorted(ts, reverse=True)
        assert max(ts) < sched.num_train_timesteps
        assert min(ts) >= 0

    def test_leading_timesteps_are_descending(self):
        sched = DDIMScheduler(num_inference_steps=8, timestep_spacing="leading")
        ts = cast(list[int], sched.timesteps.tolist())
        assert ts == sorted(ts, reverse=True)

    def test_unsupported_beta_schedule_raises(self):
        with pytest.raises(ValueError, match="beta_schedule"):
            DDIMScheduler(beta_schedule="banana")  # ty: ignore[invalid-argument-type]

    def test_zero_snr_makes_terminal_alpha_zero(self):
        sched = DDIMScheduler(rescale_betas_zero_snr=True)
        # After rescale the final alpha_cumprod should be ~0.
        assert item_float(sched.alphas_cumprod[-1]) < 1e-5

    def test_no_zero_snr_keeps_alphas_positive(self):
        sched = DDIMScheduler(rescale_betas_zero_snr=False)
        assert item_float(sched.alphas_cumprod[-1]) > 0.0

    def test_set_alpha_to_one(self):
        sched = DDIMScheduler(set_alpha_to_one=True)
        assert item_float(sched.final_alpha_cumprod) == pytest.approx(1.0)

    def test_step_shape_preserved(self):
        sched = DDIMScheduler(num_inference_steps=4)
        sample = mx.random.normal((2, 4, 8))
        model_out = mx.random.normal((2, 4, 8))
        out = sched.step(model_out, sched.timesteps[0], sample)
        assert out.shape == sample.shape

    def test_step_accepts_int_or_mxarray_timestep(self):
        sched = DDIMScheduler(num_inference_steps=4)
        sample = mx.zeros((1, 4))
        model_out = mx.ones((1, 4))
        as_int = sched.step(model_out, item_int(sched.timesteps[0]), sample)
        as_arr = sched.step(model_out, sched.timesteps[0], sample)
        assert mx.allclose(as_int, as_arr).item()

    def test_epsilon_prediction_matches_formula(self):
        """At eta=0, epsilon DDIM step is the closed-form interpolation."""
        sched = DDIMScheduler(
            prediction_type="epsilon",
            rescale_betas_zero_snr=False,
            num_inference_steps=10,
        )
        sample = mx.ones((1, 4))
        eps = mx.zeros((1, 4))  # zero noise prediction → x0 = sample / sqrt(alpha_t)
        t = sched.timesteps[0]
        out = sched.step(eps, t, sample)

        t_int = item_int(t)
        prev_t = sched._prev_timestep(t_int)
        alpha_t = sched.alphas_cumprod[t_int]
        alpha_prev = sched.alphas_cumprod[prev_t] if prev_t >= 0 else sched.final_alpha_cumprod
        # pred_x0 = sample / sqrt(alpha_t); pred_eps = 0 → out = sqrt(alpha_prev) * pred_x0
        expected = mx.sqrt(alpha_prev) * (sample / mx.sqrt(alpha_t))
        assert mx.allclose(out, expected).item()

    def test_v_prediction_runs(self):
        sched = DDIMScheduler(prediction_type="v_prediction", num_inference_steps=4)
        sample = mx.random.normal((1, 4))
        v = mx.random.normal((1, 4))
        out = sched.step(v, sched.timesteps[0], sample)
        assert out.shape == sample.shape

    def test_clip_sample(self):
        # Force pred_x0 to be huge; clipping bounds it to [-1, 1].
        sched = DDIMScheduler(
            prediction_type="epsilon",
            clip_sample=True,
            rescale_betas_zero_snr=False,
            num_inference_steps=4,
        )
        sample = mx.full((1, 4), 100.0)
        eps = mx.zeros((1, 4))
        out = sched.step(eps, sched.timesteps[0], sample)
        # With clipping, magnitude is bounded by sqrt(alpha_prev) * 1
        assert item_float(mx.max(mx.abs(out))) <= 1.0

    def test_add_noise_at_zero_returns_sample(self):
        """At the lowest timestep (alpha≈1), add_noise ≈ original."""
        sched = DDIMScheduler(rescale_betas_zero_snr=False)
        original = mx.ones((1, 4))
        noise = mx.zeros((1, 4))
        out = sched.add_noise(original, noise, 0)
        # alpha_cumprod[0] is just (1 - beta[0]) ≈ 1 — close to original.
        assert mx.allclose(out, original, atol=1e-2).item()

    def test_add_noise_with_zero_original(self):
        sched = DDIMScheduler(rescale_betas_zero_snr=False)
        original = mx.zeros((1, 4))
        noise = mx.ones((1, 4))
        t = 500
        out = sched.add_noise(original, noise, t)
        expected = mx.sqrt(1.0 - sched.alphas_cumprod[t]) * noise
        assert mx.allclose(out, expected).item()


class TestFlowMatchDiffusersParity:
    def test_sigmas_descend_with_terminal_zero(self):
        sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
        sched.set_timesteps(num_inference_steps=4)
        assert sched.sigmas is not None
        sigmas = [item_float(s) for s in sched.sigmas]
        assert sigmas[0] == pytest.approx(1.0)
        assert sigmas[-1] == 0.0
        assert all(a > b for a, b in zip(sigmas[:-1], sigmas[1:], strict=False))

    def test_timesteps_descend(self):
        sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
        sched.set_timesteps(num_inference_steps=4)
        assert sched.timesteps is not None
        ts = [item_float(t) for t in sched.timesteps]
        assert all(a > b for a, b in zip(ts[:-1], ts[1:], strict=False))

    def test_euler_loop_recovers_clean_sample(self):
        # The flow-matching path is x(sigma) = sigma * noise + (1 - sigma) * x0,
        # whose velocity (noise - x0) is constant. Exact Euler integration from
        # pure noise (sigma = 1) must therefore land exactly on x0 (sigma = 0).
        sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
        sched.set_timesteps(num_inference_steps=8)
        x0 = mx.arange(8, dtype=mx.float32).reshape(1, 8) / 8.0
        noise = mx.ones((1, 8)) * 3.0
        velocity = noise - x0
        x = noise
        assert sched.timesteps is not None
        for t in sched.timesteps:
            x = sched.step(velocity, t, x)
        assert mx.allclose(x, x0, atol=1e-5).item()

    def test_step_past_end_raises(self):
        sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
        sched.set_timesteps(num_inference_steps=2)
        x = mx.zeros((1, 4))
        v = mx.ones((1, 4))
        assert sched.timesteps is not None
        x = sched.step(v, sched.timesteps[0], x)
        x = sched.step(v, sched.timesteps[1], x)
        with pytest.raises(RuntimeError):
            sched.step(v, sched.timesteps[1], x)


class TestFlowMatchShiftedSchedule:
    @pytest.mark.parametrize("shift", [0.5, 3.0])
    def test_sigmas_descend_with_terminal_zero(self, shift):
        sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=shift)
        sched.set_timesteps(num_inference_steps=8)
        assert sched.sigmas is not None
        sigmas = [item_float(s) for s in sched.sigmas]
        # shift reparametrizes the spacing but keeps the 1 → 0 envelope:
        # sigma(1) = shift/(1 + (shift-1)) = 1, and the terminal 0.0 is appended.
        assert sigmas[0] == pytest.approx(1.0)
        assert sigmas[-1] == 0.0
        assert all(a > b for a, b in zip(sigmas[:-1], sigmas[1:], strict=False))

    @pytest.mark.parametrize("shift", [0.5, 3.0])
    def test_euler_loop_recovers_clean_sample(self, shift):
        # The linear flow-matching path has constant velocity (noise - x0), so
        # exact Euler integration recovers x0 regardless of sigma spacing —
        # shift only moves the interior grid points.
        sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=shift)
        sched.set_timesteps(num_inference_steps=8)
        x0 = mx.arange(8, dtype=mx.float32).reshape(1, 8) / 8.0
        noise = mx.ones((1, 8)) * 3.0
        velocity = noise - x0
        x = noise
        assert sched.timesteps is not None
        for t in sched.timesteps:
            x = sched.step(velocity, t, x)
        assert mx.allclose(x, x0, atol=1e-5).item()


class TestDynamicShiftExtrapolation:
    @pytest.mark.parametrize("num_tokens", [64, 128, 100000])
    def test_out_of_range_tokens_stay_finite_and_descending(self, num_tokens):
        # 64/128 sit below base_tokens=1024, 100000 above max_tokens=4096 —
        # the shift is linearly extrapolated. Very large token counts saturate
        # the leading sigmas at exactly 1.0, so descent is non-strict.
        sigmas = dynamic_shift_schedule(num_steps=6, num_tokens=num_tokens)
        assert len(sigmas) == 7
        for s in sigmas:
            assert math.isfinite(s)
        assert sigmas[0] == pytest.approx(1.0)
        assert sigmas[-1] == 0.0
        assert all(a >= b for a, b in zip(sigmas[:-1], sigmas[1:], strict=False))

    def test_stretch_terminal_out_of_range_raises(self):
        # terminal=1.0 would divide by zero in the stretch scale factor and
        # collapse every non-zero sigma to 1.0 (all denoising in the final
        # step) — reject it, and negative terminals, up front.
        with pytest.raises(ValueError):
            dynamic_shift_schedule(num_steps=6, num_tokens=2048, stretch=True, terminal=1.0)
        with pytest.raises(ValueError):
            dynamic_shift_schedule(num_steps=6, num_tokens=2048, stretch=True, terminal=-0.1)


class TestTimestepEmbeddingParams:
    def test_scale_is_pre_sincos_angle_multiplier(self):
        # args = scale * (t * freqs), so emb(scale=2, t) == emb(scale=1, 2t).
        t = mx.array([3.0, 17.0])
        a = get_timestep_embedding(t, embedding_dim=16, scale=2.0)
        b = get_timestep_embedding(t * 2.0, embedding_dim=16, scale=1.0)
        assert mx.allclose(a, b, atol=1e-6).item()
        # And it is an observable change vs the default.
        c = get_timestep_embedding(t, embedding_dim=16, scale=1.0)
        assert not mx.allclose(a, c).item()

    def test_max_period_one_collapses_all_frequencies(self):
        # max_period=1 → log(max_period)=0 → every frequency is exactly 1, so
        # each half is a constant column of cos(t) / sin(t).
        t = mx.array([3.0, 17.0])
        out = get_timestep_embedding(t, embedding_dim=16, max_period=1.0)
        expected = mx.concatenate(
            [
                mx.broadcast_to(mx.cos(t)[:, None], (2, 8)),
                mx.broadcast_to(mx.sin(t)[:, None], (2, 8)),
            ],
            axis=-1,
        )
        assert mx.allclose(out, expected, atol=1e-5).item()

    def test_downscale_freq_shift_changes_interior_frequencies(self):
        # The shift rescales the exponent denominator (half - shift). The
        # zeroth frequency has exponent 0 and is unaffected; the rest move.
        t = mx.array([3.0, 17.0])
        a = get_timestep_embedding(t, embedding_dim=16, downscale_freq_shift=0.0)
        b = get_timestep_embedding(t, embedding_dim=16, downscale_freq_shift=1.0)
        assert a.shape == b.shape == (2, 16)
        assert not mx.allclose(a, b).item()
        # Columns 0 (cos half) and 8 (sin half) carry frequency index 0.
        assert mx.allclose(a[:, [0, 8]], b[:, [0, 8]]).item()


class TestDDIMScheduleConsistency:
    def test_prev_timestep_matches_schedule_trailing(self):
        sched = DDIMScheduler(num_inference_steps=7, timestep_spacing="trailing")
        ts = [item_int(t) for t in sched.timesteps]
        for cur, nxt in zip(ts[:-1], ts[1:], strict=False):
            assert sched._prev_timestep(cur) == nxt

    def test_prev_timestep_matches_schedule_leading(self):
        sched = DDIMScheduler(num_inference_steps=7, timestep_spacing="leading")
        ts = [item_int(t) for t in sched.timesteps]
        for cur, nxt in zip(ts[:-1], ts[1:], strict=False):
            assert sched._prev_timestep(cur) == nxt

    def test_step_with_timestep_outside_schedule_raises(self):
        sched = DDIMScheduler(num_inference_steps=8)
        x = mx.zeros((1, 4))
        eps = mx.zeros((1, 4))
        with pytest.raises(ValueError):
            sched.step(eps, 5000, x)

    def test_more_inference_than_train_steps_raises(self):
        with pytest.raises(ValueError):
            DDIMScheduler(num_train_timesteps=10, num_inference_steps=20)
        sched = DDIMScheduler(num_train_timesteps=10, num_inference_steps=5)
        with pytest.raises(ValueError):
            sched.set_timesteps(20)

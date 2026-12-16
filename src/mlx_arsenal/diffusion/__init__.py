"""Diffusion primitives: timestep embeddings, schedulers, samplers, caching."""

from .adaptive_steps import CurvatureAdaptiveStepper
from .attention_cache import PerHeadAttentionCache, PerLayerAttentionCache, splice_heads
from .cfg_skip import (
    CFGSimilarityProfiler,
    CFGSkipController,
    cfg_head_similarity,
    cfg_skip_mask,
)
from .ddim import DDIMScheduler
from .guidance import (
    normalized_attention_guidance,
    posterior_mean_capped_guidance,
    trajectory_guidance_scale,
)
from .mask_reuse import HeadMaskCache, pooled_qk, qk_drift
from .masked_decode import (
    TokenStats,
    apply_block_edits,
    block_ranges,
    drift_probe_masks,
    drift_remask,
    edit_transfer,
    entropy_bound_transfer,
    factor_transfer,
    frontier_transfer,
    prefix_budget_transfer,
    threshold_transfer,
    token_prob,
    token_stats,
    topk_transfer,
    transfer_schedule,
)
from .samplers import (
    classifier_free_guidance,
    euler_step,
    hindsight_correct,
    hindsight_node_weight,
)
from .schedulers import (
    FlowMatchEulerDiscreteScheduler,
    dynamic_shift_schedule,
    get_sampling_sigmas,
)
from .seacache import sea_filter
from .softcache import SoftCacheController, SoftCacheDecision, regrid_tail
from .teacache import TeaCacheController
from .timestep import TimestepEmbedding, get_timestep_embedding
from .uniform_decode import (
    StableConfidentStopping,
    linear_temperature,
    renoise,
    uniform_canvas,
)
from .unipc import UniPCMultistepScheduler, unipc_weights, x0_from_model_output
from .verified_cache import VerifiedFeatureCache, geometric_threshold
from .window_residual import WindowResidualController

__all__ = [
    "CFGSimilarityProfiler",
    "CFGSkipController",
    "CurvatureAdaptiveStepper",
    "DDIMScheduler",
    "FlowMatchEulerDiscreteScheduler",
    "HeadMaskCache",
    "PerHeadAttentionCache",
    "PerLayerAttentionCache",
    "SoftCacheController",
    "SoftCacheDecision",
    "StableConfidentStopping",
    "TeaCacheController",
    "TimestepEmbedding",
    "TokenStats",
    "VerifiedFeatureCache",
    "WindowResidualController",
    "apply_block_edits",
    "block_ranges",
    "cfg_head_similarity",
    "cfg_skip_mask",
    "classifier_free_guidance",
    "drift_probe_masks",
    "drift_remask",
    "dynamic_shift_schedule",
    "edit_transfer",
    "entropy_bound_transfer",
    "euler_step",
    "UniPCMultistepScheduler",
    "unipc_weights",
    "x0_from_model_output",
    "factor_transfer",
    "frontier_transfer",
    "prefix_budget_transfer",
    "geometric_threshold",
    "get_sampling_sigmas",
    "get_timestep_embedding",
    "hindsight_correct",
    "hindsight_node_weight",
    "linear_temperature",
    "normalized_attention_guidance",
    "pooled_qk",
    "posterior_mean_capped_guidance",
    "qk_drift",
    "regrid_tail",
    "renoise",
    "sea_filter",
    "splice_heads",
    "threshold_transfer",
    "token_prob",
    "token_stats",
    "topk_transfer",
    "trajectory_guidance_scale",
    "transfer_schedule",
    "uniform_canvas",
]

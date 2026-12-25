# RoPE

::: mlx_arsenal.rope
    options:
      show_submodules: true

## Moving cached keys to new positions

When tokens are inserted or deleted before a cached token, its key was rotated
for a position it no longer has. RoPE rotations add up, so rotating the cached
key by the position shift gives the key at the new position, without the
original features. Values carry no position and are reused as they are. This is
the displacement correction of *TideCache*
([arXiv 2612.26137](https://arxiv.org/abs/2612.26137)).

```python
import mlx.core as mx
from mlx_arsenal.rope import apply_rotary_emb, rope_frequencies_1d


def move_cached_keys(keys, old_positions, new_positions, *, theta=10000.0, interleaved=True):
    """Re-rotate ``(B, H, S, D)`` keys, cached after RoPE, to new positions."""
    shift = new_positions - old_positions  # (S,), signed
    cos, sin = rope_frequencies_1d(keys.shape[-1], shift, theta=theta)
    return apply_rotary_emb(keys, cos, sin, interleaved=interleaved, seq_axis=2)


# Tokens 3 and 4 of 8 were deleted: keep the others and close the gap.
kept = mx.array([0, 1, 2, 5, 6, 7])
moved_keys = move_cached_keys(keys[:, :, kept], kept, mx.arange(6))
moved_values = values[:, :, kept]
```

- Use the same `theta`, scaling factors and pair layout as the model. For N-D
  RoPE, pass one shift per axis to `rope_frequencies_nd`.
- Keep the keys as first cached and always rotate those by the total shift.
  Rotating an already moved key again adds rounding each time. In bfloat16,
  a shift of 40 done in one rotation was off by at most 0.014, against 0.23
  in 40 rotations of 1.
- Only the position is corrected. With bidirectional attention, an edit also
  changes the features of the tokens around it: TideCache recomputes a window
  around each edit and refreshes the whole cache periodically. That policy
  stays with the caller.

In float32 the moved keys match keys rotated directly at the new positions to
within 4e-6 (random keys of unit variance, head dim 64, shifts from −3 to 40,
both pair layouts).

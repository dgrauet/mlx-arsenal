"""Release the weights of each block after use, for models that keep all their blocks.

:class:`~mlx_arsenal.streaming.BlockStreamer` rebinds one shared block module,
so the model has to be written around it. :class:`BlockReleaser` leaves the
model as it is: every block stays in place, holds lazy arrays that MLX reads
from the checkpoint when the block runs, and gets new lazy arrays afterwards.
About one block is in memory at a time, and the arithmetic does not change.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import cast

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

__all__ = ["BlockReleaser", "BlockWeights", "group_block_weights"]

BlockWeights = dict[int, list[tuple[str, mx.array]]]
"""Per block index, its ``(parameter name inside the block, array)`` pairs."""


def group_block_weights(weights: Mapping[str, mx.array], block_prefix: str) -> BlockWeights:
    """Split a flat weight dict by block index.

    Args:
        weights: Weights by name, e.g. the dict :func:`mlx.core.load` returns.
        block_prefix: Prefix of the block weights, e.g. ``"dit.blocks."``.
            Keys of the form ``f"{block_prefix}{i}.{name}"`` belong to block
            ``i``; the others are ignored.

    Returns:
        ``{i: [(name, array), ...]}``, in the order of ``weights``. No array
        is evaluated.
    """
    groups: BlockWeights = {}
    for key, value in weights.items():
        if not key.startswith(block_prefix):
            continue
        index, _, name = key[len(block_prefix) :].partition(".")
        if index.isdecimal():
            groups.setdefault(int(index), []).append((name, value))
    return groups


class BlockReleaser:
    """Give blocks fresh lazy weights once they have run.

    Call :meth:`release` in the block loop, **after** evaluating the block's
    output (and anything else computed from its weights, such as cached keys
    and values): an unevaluated output keeps the old weights alive::

        def read():
            return group_block_weights(mx.load(path), "dit.blocks.")

        releaser = BlockReleaser(model.blocks, read)
        for index, block in enumerate(model.blocks):
            x = block(x)
            mx.eval(x)
            releaser.release(index)

    MLX frees the old arrays when the GPU commands that read them complete, so
    a second block can briefly be in memory. Freed buffers go to MLX's cache;
    bound it with ``mx.set_cache_limit`` so that it does not grow to the size
    of the model. Do not evaluate the block parameters after loading the model
    (``mx.eval(model.parameters())``), which would read every block at once.

    Args:
        blocks: The modules to stream, in index order. They must already hold
            their weights, lazily or not.
        read: Opens the checkpoint again and returns fresh lazy arrays for
            every block, named and typed as the blocks use them (apply key
            renames and ``astype`` there). Called once here, then once per
            pass over the blocks.

    Raises:
        ValueError: If the weights ``read`` returns differ from a block's
            parameters in name, shape or dtype: releasing would then change
            the output, or fail halfway. This happens when a model is
            quantized or cast after loading. Values are not compared, so a
            LoRA fused into the resident weights is **not** detected; fuse it
            in ``read``.
    """

    def __init__(self, blocks: Sequence[nn.Module], read: Callable[[], BlockWeights]) -> None:
        self._blocks = blocks
        self._read = read
        self._pending = read()
        for index, block in enumerate(blocks):
            expected = _specs(cast(list[tuple[str, mx.array]], tree_flatten(block.parameters())))
            stored = _specs(self._pending.get(index, []))
            if expected != stored:
                names = sorted(
                    name
                    for name in expected.keys() | stored.keys()
                    if expected.get(name) != stored.get(name)
                )
                raise ValueError(
                    f"block {index} differs from the weights read again for it on {names[:5]} "
                    "(name, shape or dtype)"
                )

    def release(self, index: int) -> None:
        """Replace the weights of block ``index`` with lazy arrays not read yet."""
        if not 0 <= index < len(self._blocks):
            raise IndexError(f"block {index} out of range for {len(self._blocks)} blocks")
        if index not in self._pending:
            self._pending = self._read()
        self._blocks[index].load_weights(self._pending.pop(index))


def _specs(weights: list[tuple[str, mx.array]]) -> dict[str, tuple[tuple[int, ...], mx.Dtype]]:
    return {name: (tuple(value.shape), value.dtype) for name, value in weights}

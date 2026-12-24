"""Tests for releasing block weights after use."""

import gc
from collections.abc import Callable
from typing import cast

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from mlx_arsenal.streaming import BlockReleaser, BlockWeights, group_block_weights

DIM = 8


def _flat(module: nn.Module) -> dict[str, mx.array]:
    return dict(cast(list[tuple[str, mx.array]], tree_flatten(module.parameters())))


class _Block(nn.Module):
    def __init__(self, dim: int = DIM) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.mlp = [nn.Linear(dim, dim), nn.Linear(dim, dim)]

    def __call__(self, x: mx.array) -> mx.array:
        h = self.norm(x)
        return x + self.mlp[1](nn.gelu(self.mlp[0](h)))


class _Model(nn.Module):
    """Blocks run in a loop that evaluates each one, as a streamed model does."""

    def __init__(self, depth: int = 3, dim: int = DIM) -> None:
        super().__init__()
        self.blocks = [_Block(dim) for _ in range(depth)]

    def run(self, x: mx.array, releaser: BlockReleaser | None = None) -> mx.array:
        for index, block in enumerate(self.blocks):
            x = block(x)
            mx.eval(x)
            if releaser is not None:
                releaser.release(index)
        return x


def _checkpoint(tmp_path, model: nn.Module) -> str:
    path = str(tmp_path / "model.safetensors")
    weights: dict[str, mx.array] = {f"dit.{k}": v for k, v in _flat(model).items()}
    weights["dit.head.weight"] = mx.zeros((2, 2))
    mx.save_safetensors(path, weights)
    return path


def _reader(path: str, calls: list[int] | None = None) -> Callable[[], BlockWeights]:
    def read() -> BlockWeights:
        if calls is not None:
            calls.append(1)
        loaded = mx.load(path)
        assert isinstance(loaded, dict)
        return group_block_weights(loaded, "dit.blocks.")

    return read


def _models(tmp_path, depth: int = 3, dim: int = DIM) -> tuple[_Model, _Model, str]:
    """A resident model, and a second one with the same weights read lazily from the file."""
    mx.random.seed(0)
    resident = _Model(depth, dim)
    mx.eval(resident.parameters())
    path = _checkpoint(tmp_path, resident)
    streamed = _Model(depth, dim)
    for index, weights in _reader(path)().items():
        streamed.blocks[index].load_weights(weights)
    return resident, streamed, path


class TestGroupBlockWeights:
    def test_groups_by_index_and_strips_the_prefix(self):
        a, b, c = mx.zeros((1,)), mx.zeros((2,)), mx.zeros((3,))
        weights = {
            "dit.blocks.0.mlp.0.weight": a,
            "dit.blocks.10.norm.weight": b,
            "dit.blocks.0.norm.weight": c,
            "dit.blocks.extra.weight": a,
            "dit.head.weight": a,
            "vae.blocks.1.norm.weight": a,
        }
        groups = group_block_weights(weights, "dit.blocks.")
        assert set(groups) == {0, 10}
        assert [name for name, _ in groups[0]] == ["mlp.0.weight", "norm.weight"]
        assert groups[0][0][1] is a
        assert groups[10][0][1] is b


class TestBlockReleaser:
    def test_output_is_unchanged_over_several_passes(self, tmp_path):
        resident, streamed, path = _models(tmp_path)
        releaser = BlockReleaser(streamed.blocks, _reader(path))
        x = mx.random.normal((2, 5, DIM), key=mx.random.key(1))
        for _ in range(3):
            assert mx.array_equal(streamed.run(x, releaser), resident.run(x)).item()

    def test_release_replaces_every_array_of_that_block_only(self, tmp_path):
        resident, streamed, path = _models(tmp_path)
        releaser = BlockReleaser(streamed.blocks, _reader(path))
        # The old arrays stay referenced, so a new one cannot take the identity of a freed one.
        before = [_flat(block) for block in streamed.blocks]
        releaser.release(1)
        for index, (block, old) in enumerate(zip(streamed.blocks, before, strict=True)):
            now = _flat(block)
            assert all((now[name] is not old[name]) == (index == 1) for name in old)
        now = _flat(streamed.blocks[1])
        for name, value in _flat(resident.blocks[1]).items():
            assert mx.array_equal(now[name], value).item()

    def test_reads_the_checkpoint_once_per_pass(self, tmp_path):
        _, streamed, path = _models(tmp_path)
        calls: list[int] = []
        releaser = BlockReleaser(streamed.blocks, _reader(path, calls))
        x = mx.ones((1, 2, DIM))
        assert len(calls) == 1
        streamed.run(x, releaser)
        assert len(calls) == 1
        streamed.run(x, releaser)
        assert len(calls) == 2

    def test_only_about_one_block_stays_in_memory(self, tmp_path):
        depth, dim = 6, 512
        resident, streamed, path = _models(tmp_path, depth, dim)
        one_block = sum(v.nbytes for v in _flat(resident.blocks[0]).values())
        del resident
        releaser = BlockReleaser(streamed.blocks, _reader(path))
        x = mx.ones((1, 2, dim))
        mx.eval(x)
        gc.collect()
        mx.synchronize()
        mx.reset_peak_memory()
        start = mx.get_active_memory()
        out = streamed.run(x, releaser)
        mx.synchronize()  # the GPU stream holds the last weights until its commands complete
        assert mx.get_active_memory() - start < 0.5 * one_block
        assert mx.get_peak_memory() - start < 3 * one_block
        # Control: without the release every block stays resident.
        out = streamed.run(x)
        assert mx.get_active_memory() - start > (depth - 1) * one_block
        del out

    def test_rejects_weights_stored_in_another_dtype(self, tmp_path):
        _, streamed, path = _models(tmp_path)
        streamed.blocks[2].set_dtype(mx.float16)
        with pytest.raises(ValueError, match=r"block 2 .*mlp\.0\.bias"):
            BlockReleaser(streamed.blocks, _reader(path))

    def test_rejects_missing_and_extra_parameters(self, tmp_path):
        _, streamed, path = _models(tmp_path)

        def read() -> BlockWeights:
            weights = _reader(path)()
            weights[1] = [(n.replace("norm.weight", "norm.scale"), v) for n, v in weights[1]]
            return weights

        with pytest.raises(ValueError, match=r"block 1 .*norm\.scale.*norm\.weight"):
            BlockReleaser(streamed.blocks, read)

    def test_rejects_a_checkpoint_without_every_block(self, tmp_path):
        _, streamed, path = _models(tmp_path)
        with pytest.raises(ValueError, match="block 3 "):
            BlockReleaser([*streamed.blocks, _Block()], _reader(path))

    def test_unknown_index_raises(self, tmp_path):
        _, streamed, path = _models(tmp_path)
        releaser = BlockReleaser(streamed.blocks, _reader(path))
        for index in (3, -1):
            with pytest.raises(IndexError, match="block"):
                releaser.release(index)

from __future__ import annotations

from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from coola.equality import objects_are_equal
from coola.utils.imports import module_available

from startorch.plot import hist_sequence, plot_sequence
from startorch.plot.sequence import (
    _prepare_lines,
    _prepare_values,
    _resolve_torch_generator,
    _scale_batch,
)
from startorch.tensor import Full, Normal, TensorGenerator, Uniform
from startorch.testing import matplotlib_available
from startorch.utils.seed import get_torch_generator

if module_available("matplotlib"):
    from matplotlib import pyplot as plt

###################################
#     Tests for hist_sequence     #
###################################


@matplotlib_available
@pytest.mark.parametrize("generator", [Uniform(), Normal()])
def test_hist_sequence_generator(generator: TensorGenerator) -> None:
    assert isinstance(hist_sequence(generator, batch_size=2, seq_len=6), plt.Figure)


@matplotlib_available
@pytest.mark.parametrize("scale", ["identity", "log", "log10", "log2", "log1p", "asinh"])
def test_hist_sequence_scale(scale: str) -> None:
    assert isinstance(hist_sequence(Uniform(), batch_size=2, seq_len=6, scale=scale), plt.Figure)


@pytest.mark.parametrize("seq_len", [1, 2, 4])
def test_hist_sequence_seq_len(seq_len: int) -> None:
    ax = Mock()
    with patch(
        "startorch.plot.sequence.plt.subplots",
        lambda *args, **kwargs: (Mock(), ax),  # noqa: ARG005
    ):
        hist_sequence(Uniform(), seq_len=seq_len, batch_size=1)
        assert ax.hist.call_args_list[0].args[0].shape[0] == seq_len


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_hist_sequence_batch_size(batch_size: int) -> None:
    ax = Mock()
    with patch(
        "startorch.plot.sequence.plt.subplots",
        lambda *args, **kwargs: (Mock(), ax),  # noqa: ARG005
    ):
        hist_sequence(Uniform(), seq_len=1, batch_size=batch_size)
        assert ax.hist.call_args_list[0].args[0].shape[0] == batch_size


@pytest.mark.parametrize("num_batches", [1, 2, 4])
def test_hist_sequence_num_batches(num_batches: int) -> None:
    ax = Mock()
    with patch(
        "startorch.plot.sequence.plt.subplots",
        lambda *args, **kwargs: (Mock(), ax),  # noqa: ARG005
    ):
        hist_sequence(Uniform(), seq_len=1, batch_size=1, num_batches=num_batches)
        assert ax.hist.call_args_list[0].args[0].shape[0] == num_batches


@pytest.mark.parametrize("seed", [1, 2, 4])
def test_hist_sequence_rng(seed: int) -> None:
    ax = Mock()
    with patch(
        "startorch.plot.sequence.plt.subplots",
        lambda *args, **kwargs: (Mock(), ax),  # noqa: ARG005
    ):
        hist_sequence(Uniform(), rng=seed)
        hist_sequence(Uniform(), rng=get_torch_generator(seed))
        assert objects_are_equal(
            ax.hist.call_args_list[0].args[0], ax.hist.call_args_list[1].args[0]
        )


@patch("coola.utils.imports.package.module_available", lambda _: False)
def test_hist_sequence_no_matplotlib() -> None:
    with pytest.raises(RuntimeError, match=r"'matplotlib' package is required but not installed."):
        hist_sequence(Uniform())


###################################
#     Tests for plot_sequence     #
###################################


@matplotlib_available
@pytest.mark.parametrize("generator", [Uniform(), Normal()])
def test_plot_sequence_generator(generator: TensorGenerator) -> None:
    assert isinstance(plot_sequence(generator, batch_size=2, seq_len=6), plt.Figure)


@pytest.mark.parametrize("seq_len", [1, 2, 4])
def test_plot_sequence_seq_len(seq_len: int) -> None:
    ax = Mock()
    with patch(
        "startorch.plot.sequence.plt.subplots",
        lambda *args, **kwargs: (Mock(), ax),  # noqa: ARG005
    ):
        plot_sequence(Uniform(), seq_len=seq_len)
        assert ax.plot.call_args_list[0].args[0].shape[0] == seq_len


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_plot_sequence_batch_size(batch_size: int) -> None:
    ax = Mock()
    with patch(
        "startorch.plot.sequence.plt.subplots",
        lambda *args, **kwargs: (Mock(), ax),  # noqa: ARG005
    ):
        plot_sequence(Uniform(), batch_size=batch_size)
        assert len(ax.plot.call_args_list) == batch_size


@pytest.mark.parametrize("num_batches", [1, 2, 4])
def test_plot_sequence_num_batches(num_batches: int) -> None:
    ax = Mock()
    with patch(
        "startorch.plot.sequence.plt.subplots",
        lambda *args, **kwargs: (Mock(), ax),  # noqa: ARG005
    ):
        plot_sequence(Uniform(), batch_size=1, num_batches=num_batches)
        assert len(ax.plot.call_args_list) == num_batches


@pytest.mark.parametrize("seed", [1, 2, 4])
def test_plot_sequence_rng(seed: int) -> None:
    ax = Mock()
    with patch(
        "startorch.plot.sequence.plt.subplots",
        lambda *args, **kwargs: (Mock(), ax),  # noqa: ARG005
    ):
        plot_sequence(Uniform(), rng=seed)
        plot_sequence(Uniform(), rng=get_torch_generator(seed))
        assert objects_are_equal(
            ax.plot.call_args_list[0].args[0], ax.plot.call_args_list[1].args[0]
        )


@patch("coola.utils.imports.package.module_available", lambda _: False)
def test_plot_sequence_no_matplotlib() -> None:
    with pytest.raises(RuntimeError, match=r"'matplotlib' package is required but not installed."):
        plot_sequence(Uniform())


@matplotlib_available
def test_plot_sequence_one_line_per_feature() -> None:
    fig = plot_sequence(Uniform(), seq_len=4, feature_size=3)
    assert len(fig.axes[0].lines) == 3


#####################################
#     Tests for _prepare_values     #
#####################################


def test_prepare_values() -> None:
    values = _prepare_values(
        Full(1.0), seq_len=3, batch_size=2, num_batches=2, feature_size=2, rng=1
    )
    assert objects_are_equal(values, np.ones(24, dtype=np.float32))


def test_prepare_values_scale() -> None:
    values = _prepare_values(
        Full(1.0), seq_len=1, batch_size=1, num_batches=1, feature_size=1, rng=1, scale="log"
    )
    assert objects_are_equal(values, np.zeros(1, dtype=np.float32))


def test_prepare_values_seed_or_generator() -> None:
    kwargs = {"seq_len": 3, "batch_size": 2, "num_batches": 1, "feature_size": 1}
    assert objects_are_equal(
        _prepare_values(Uniform(), rng=1, **kwargs),
        _prepare_values(Uniform(), rng=get_torch_generator(1), **kwargs),
    )


####################################
#     Tests for _prepare_lines     #
####################################


def test_prepare_lines_one_line_per_feature() -> None:
    lines = _prepare_lines(Full(1.0), seq_len=4, batch_size=2, num_batches=3, feature_size=5, rng=1)
    assert [line.shape for line in lines] == [(4,)] * 30


##################################
#     Tests for _scale_batch     #
##################################


def test_scale_batch_identity() -> None:
    assert _scale_batch(torch.arange(10).view(2, 5)).allclose(
        torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]])
    )


def test_scale_batch_log() -> None:
    assert _scale_batch(torch.arange(10).add(1).view(2, 5), scale="log").allclose(
        torch.tensor(
            [
                [
                    0.0,
                    0.6931471824645996,
                    1.0986123085021973,
                    1.3862943649291992,
                    1.6094379425048828,
                ],
                [
                    1.7917594909667969,
                    1.945910096168518,
                    2.079441547393799,
                    2.1972246170043945,
                    2.3025851249694824,
                ],
            ]
        )
    )


def test_scale_batch_log10() -> None:
    assert _scale_batch(torch.arange(10).add(1).view(2, 5), scale="log10").allclose(
        torch.tensor(
            [
                [
                    0.0,
                    0.3010300099849701,
                    0.4771212637424469,
                    0.6020600199699402,
                    0.6989700198173523,
                ],
                [
                    0.778151273727417,
                    0.8450980186462402,
                    0.9030900001525879,
                    0.9542425274848938,
                    1.0,
                ],
            ]
        )
    )


def test_scale_batch_log1p() -> None:
    assert _scale_batch(torch.arange(10).view(2, 5), scale="log1p").allclose(
        torch.tensor(
            [
                [
                    0.0,
                    0.6931471824645996,
                    1.0986123085021973,
                    1.3862943649291992,
                    1.6094379425048828,
                ],
                [
                    1.7917594909667969,
                    1.945910096168518,
                    2.079441547393799,
                    2.1972246170043945,
                    2.3025851249694824,
                ],
            ]
        )
    )


def test_scale_batch_log2() -> None:
    assert _scale_batch(torch.arange(10).add(1).view(2, 5), scale="log2").allclose(
        torch.tensor(
            [
                [0.0, 1.0, 1.5849624872207642, 2.0, 2.321928024291992],
                [
                    2.5849626064300537,
                    2.8073549270629883,
                    3.0,
                    3.1699249744415283,
                    3.321928024291992,
                ],
            ]
        )
    )


def test_scale_batch_asinh() -> None:
    assert _scale_batch(torch.arange(10).view(2, 5), scale="asinh").allclose(
        torch.tensor(
            [
                [
                    0.0,
                    0.8813735842704773,
                    1.4436354637145996,
                    1.8184465169906616,
                    2.094712495803833,
                ],
                [
                    2.3124382495880127,
                    2.4917798042297363,
                    2.644120693206787,
                    2.776472330093384,
                    2.893444061279297,
                ],
            ]
        )
    )


def test_scale_batch_incorrect_scale() -> None:
    with pytest.raises(ValueError, match=r"scale must be one of"):
        _scale_batch(torch.arange(10).view(2, 5), scale="incorrect")


##############################################
#     Tests for _resolve_torch_generator     #
##############################################


def test__resolve_torch_generator() -> None:
    generator = get_torch_generator(1)
    assert _resolve_torch_generator(generator) is generator


def test__resolve_torch_generator_seed() -> None:
    assert objects_are_equal(
        _resolve_torch_generator(1).get_state(), get_torch_generator(1).get_state()
    )

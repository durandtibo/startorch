from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator
from coola.utils.imports import module_available

from startorch.laws import Normal, Uniform
from startorch.plot import hist_sequence, plot_sequence, sequence
from startorch.plot.sequence import (
    _prepare_lines,
    _prepare_values,
    _scale_batch,
    _validate_sizes,
)
from startorch.processes import Hold
from startorch.testing import matplotlib_available

if module_available("matplotlib"):
    from matplotlib import pyplot as plt

if TYPE_CHECKING:
    from collections.abc import Callable

    from startorch.core import Expr


###################################
#     Tests for hist_sequence     #
###################################


@matplotlib_available
@pytest.mark.parametrize("generator", [Uniform(axes="time"), Normal(axes="time")])
def test_hist_sequence_generator(generator: Expr) -> None:
    assert isinstance(
        hist_sequence(generator, num_examples=2, sizes={"time": 6}, bins=10), plt.Figure
    )


@matplotlib_available
@pytest.mark.parametrize("scale", ["identity", "log", "log10", "log2", "log1p", "asinh"])
def test_hist_sequence_scale(scale: str) -> None:
    assert isinstance(
        hist_sequence(
            Uniform(axes="time"), num_examples=2, sizes={"time": 6}, bins=10, scale=scale
        ),
        plt.Figure,
    )


@pytest.mark.parametrize("length", [1, 2, 4])
def test_hist_sequence_length(length: int) -> None:
    ax = Mock()
    with patch(
        "startorch.plot.sequence.plt.subplots",
        lambda *args, **kwargs: (Mock(), ax),  # noqa: ARG005
    ):
        hist_sequence(Uniform(axes="time"), sizes={"time": length}, num_examples=1)
        assert ax.hist.call_args_list[0].args[0].shape[0] == length


@pytest.mark.parametrize("num_examples", [1, 2, 4])
def test_hist_sequence_num_examples(num_examples: int) -> None:
    ax = Mock()
    with patch(
        "startorch.plot.sequence.plt.subplots",
        lambda *args, **kwargs: (Mock(), ax),  # noqa: ARG005
    ):
        hist_sequence(Uniform(axes="time"), sizes={"time": 1}, num_examples=num_examples)
        assert ax.hist.call_args_list[0].args[0].shape[0] == num_examples


@pytest.mark.parametrize("num_batches", [1, 2, 4])
def test_hist_sequence_num_batches(num_batches: int) -> None:
    ax = Mock()
    with patch(
        "startorch.plot.sequence.plt.subplots",
        lambda *args, **kwargs: (Mock(), ax),  # noqa: ARG005
    ):
        hist_sequence(
            Uniform(axes="time"), sizes={"time": 1}, num_examples=1, num_batches=num_batches
        )
        assert ax.hist.call_args_list[0].args[0].shape[0] == num_batches


@pytest.mark.parametrize("seed", [1, 2, 4])
def test_hist_sequence_rng(seed: int) -> None:
    ax = Mock()
    with patch(
        "startorch.plot.sequence.plt.subplots",
        lambda *args, **kwargs: (Mock(), ax),  # noqa: ARG005
    ):
        hist_sequence(
            Uniform(axes="time"), sizes={"time": 8}, num_examples=4, rng=make_torch_generator(seed)
        )
        hist_sequence(
            Uniform(axes="time"), sizes={"time": 8}, num_examples=4, rng=make_torch_generator(seed)
        )
        assert objects_are_equal(
            ax.hist.call_args_list[0].args[0], ax.hist.call_args_list[1].args[0]
        )


def test_hist_sequence_default_sizes() -> None:
    ax = Mock()
    with patch(
        "startorch.plot.sequence.plt.subplots",
        lambda *args, **kwargs: (Mock(), ax),  # noqa: ARG005
    ):
        hist_sequence(Uniform(axes="time"))
        # 1000 steps of 10000 sequences
        assert ax.hist.call_args_list[0].args[0].shape == (10000000,)


@patch("coola.utils.imports.package.module_available", lambda _: False)
def test_hist_sequence_no_matplotlib() -> None:
    with pytest.raises(RuntimeError, match=r"'matplotlib' package is required but not installed."):
        hist_sequence(Uniform(axes="time"))


###################################
#     Tests for plot_sequence     #
###################################


@matplotlib_available
@pytest.mark.parametrize("generator", [Uniform(axes="time"), Normal(axes="time")])
def test_plot_sequence_generator(generator: Expr) -> None:
    assert isinstance(plot_sequence(generator, num_examples=2, sizes={"time": 6}), plt.Figure)


@pytest.mark.parametrize("length", [1, 2, 4])
def test_plot_sequence_length(length: int) -> None:
    ax = Mock()
    with patch(
        "startorch.plot.sequence.plt.subplots",
        lambda *args, **kwargs: (Mock(), ax),  # noqa: ARG005
    ):
        plot_sequence(Uniform(axes="time"), sizes={"time": length})
        assert ax.plot.call_args_list[0].args[0].shape[0] == length


@pytest.mark.parametrize("num_examples", [1, 2, 4])
def test_plot_sequence_num_examples(num_examples: int) -> None:
    ax = Mock()
    with patch(
        "startorch.plot.sequence.plt.subplots",
        lambda *args, **kwargs: (Mock(), ax),  # noqa: ARG005
    ):
        plot_sequence(Uniform(axes="time"), num_examples=num_examples)
        assert len(ax.plot.call_args_list) == num_examples


@pytest.mark.parametrize("num_batches", [1, 2, 4])
def test_plot_sequence_num_batches(num_batches: int) -> None:
    ax = Mock()
    with patch(
        "startorch.plot.sequence.plt.subplots",
        lambda *args, **kwargs: (Mock(), ax),  # noqa: ARG005
    ):
        plot_sequence(Uniform(axes="time"), num_examples=1, num_batches=num_batches)
        assert len(ax.plot.call_args_list) == num_batches


@pytest.mark.parametrize("seed", [1, 2, 4])
def test_plot_sequence_rng(seed: int) -> None:
    ax = Mock()
    with patch(
        "startorch.plot.sequence.plt.subplots",
        lambda *args, **kwargs: (Mock(), ax),  # noqa: ARG005
    ):
        plot_sequence(Uniform(axes="time"), rng=make_torch_generator(seed))
        plot_sequence(Uniform(axes="time"), rng=make_torch_generator(seed))
        assert objects_are_equal(
            ax.plot.call_args_list[0].args[0], ax.plot.call_args_list[1].args[0]
        )


@patch("coola.utils.imports.package.module_available", lambda _: False)
def test_plot_sequence_no_matplotlib() -> None:
    with pytest.raises(RuntimeError, match=r"'matplotlib' package is required but not installed."):
        plot_sequence(Uniform(axes="time"))


@matplotlib_available
def test_plot_sequence_one_line_per_feature() -> None:
    fig = plot_sequence(Uniform(shape=(3,), axes="time"), sizes={"time": 4})
    assert len(fig.axes[0].lines) == 3


#####################################
#     Tests for _prepare_values     #
#####################################


def test_prepare_values() -> None:
    values = _prepare_values(
        Hold(1.0),
        sizes={"time": 3},
        num_examples=2,
        num_batches=2,
        rng=make_torch_generator(1),
    )
    assert objects_are_equal(values, np.ones(12, dtype=np.float32))


def test_prepare_values_scale() -> None:
    values = _prepare_values(
        Hold(1.0),
        sizes={"time": 1},
        num_examples=1,
        num_batches=1,
        rng=make_torch_generator(1),
        scale="log",
    )
    assert objects_are_equal(values, np.zeros(1, dtype=np.float32))


def test_prepare_values_same_rng() -> None:
    kwargs = {"sizes": {"time": 3}, "num_examples": 2, "num_batches": 1}
    assert objects_are_equal(
        _prepare_values(Uniform(axes="time"), rng=make_torch_generator(1), **kwargs),
        _prepare_values(Uniform(axes="time"), rng=make_torch_generator(1), **kwargs),
    )


####################################
#     Tests for _prepare_lines     #
####################################


def test_prepare_lines_one_line_per_feature() -> None:
    lines = _prepare_lines(
        Hold([1.0] * 5),
        sizes={"time": 4},
        num_examples=2,
        num_batches=3,
        rng=make_torch_generator(1),
    )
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


@pytest.mark.parametrize("plot", [hist_sequence, plot_sequence])
@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"sizes": {"time": 0}}, r"sizes\['time'\]"),
        ({"num_examples": 0}, "num_examples"),
        ({"num_batches": 0}, "num_batches"),
    ],
)
@matplotlib_available
def test_sequence_plot_incorrect_size(plot: Callable, kwargs: dict, name: str) -> None:
    with pytest.raises(ValueError, match=rf"{name} must be greater than or equal to 1"):
        plot(Hold(1.0), **kwargs)


#####################################
#     Tests for _validate_sizes     #
#####################################


def test_validate_sizes() -> None:
    _validate_sizes(num_batches=1, num_examples=2)


def test_validate_sizes_too_low() -> None:
    with pytest.raises(ValueError, match=r"num_examples must be greater than or equal to 1"):
        _validate_sizes(num_examples=0)


def test_validate_sizes_not_integer() -> None:
    with pytest.raises(TypeError, match=r"sizes\['time'\] must be"):
        _validate_sizes(**{"sizes['time']": 1.0})


def test_prepare_lines_no_time_axis() -> None:
    with pytest.raises(ValueError, match=r"no value has such an axis"):
        _prepare_lines(Uniform(), sizes={"time": 4}, num_examples=1, num_batches=1, rng=None)


#########################################
#     Tests for the optional import     #
#########################################


def test_import_without_matplotlib() -> None:
    spec = importlib.util.spec_from_file_location("_plot_without_matplotlib", sequence.__file__)
    module = importlib.util.module_from_spec(spec)
    with patch("coola.utils.imports.module_available", return_value=False):
        spec.loader.exec_module(module)
    assert not hasattr(module, "plt")

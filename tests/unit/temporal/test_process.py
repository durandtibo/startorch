from __future__ import annotations

import pytest

from startorch.core.expr import make_context
from startorch.core.var import Var
from startorch.temporal import Arange, Process, Signal
from startorch.temporal.scan import prev

#############################
#     Tests for Process     #
#############################


class Counter(Process):
    def __init__(self, start: float = 1.0) -> None:
        self._start = start
        super().__init__(init={"x": start}, step={"x": prev("x") + 1.0}, output="x")

    def _get_repr_args(self) -> dict:
        return {"start": self._start}


def test_process_sample() -> None:
    assert Counter().sample(1, length=3).tolist() == [[2.0, 3.0, 4.0]]


def test_process_repr() -> None:
    assert repr(Counter()) == "Counter(start=1.0)"


def test_process_is_abstract() -> None:
    with pytest.raises(TypeError, match=r"abstract"):
        Process(init={}, step={"x": 1.0}, output="x")


############################
#     Tests for Signal     #
############################


def test_signal_infer() -> None:
    assert Arange(shape=(2,)).infer({}) == Var("int", (2,), time=True)


def test_signal_shape() -> None:
    assert Arange(shape=(2, 3)).sample(4, length=5).shape == (4, 5, 2, 3)


def test_signal_without_length() -> None:
    with pytest.raises(ValueError, match=r"`length` is required"):
        Arange().sample(2)


def test_signal_compute_over_time_without_length() -> None:
    context = make_context(2, length=None, rng=1, device="cpu")
    with pytest.raises(ValueError, match=r"`length` is required"):
        Arange().compute_over_time({}, {}, context=context, stream=context.stream)


def test_signal_compute() -> None:
    context = make_context(2, length=3, rng=1, device="cpu")
    with pytest.raises(ValueError, match=r"computed with compute_over_time"):
        Arange().compute({}, {}, context=context, stream=context.stream)


def test_signal_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"shape"):
        Arange(shape=(-1,))


def test_signal_is_abstract() -> None:
    with pytest.raises(TypeError, match=r"abstract"):
        Signal()

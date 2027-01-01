from __future__ import annotations

import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.events.utils import FirstIndex, FirstTime

###############################
#     Tests for FirstTime     #
###############################

TIMES = torch.tensor([[3.0, 1.0], [0.5, 2.0]])


def test_first_time_apply() -> None:
    assert objects_are_equal(FirstTime().apply(TIMES), torch.tensor([1.0, 0.5]))


def test_first_time_infer() -> None:
    assert FirstTime().infer(Var("float", (4, 3))) == Var("float", (4,))


################################
#     Tests for FirstIndex     #
################################


def test_first_index_apply() -> None:
    assert objects_are_equal(FirstIndex().apply(TIMES), torch.tensor([1, 0]))


def test_first_index_infer() -> None:
    assert FirstIndex().infer(Var("float", (4, 3))) == Var("int", (4,), categories=3)

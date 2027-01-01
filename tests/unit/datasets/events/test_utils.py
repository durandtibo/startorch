from __future__ import annotations

import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.events.utils import AsCategory, FirstEvent

################################
#     Tests for AsCategory     #
################################


def test_as_category_apply() -> None:
    assert objects_are_equal(AsCategory(3).apply(torch.tensor([2.0, 0.0])), torch.tensor([2, 0]))


def test_as_category_infer() -> None:
    assert AsCategory(3).infer(Var("float", (2,))) == Var("int", (2,), categories=3)


################################
#     Tests for FirstEvent     #
################################


def test_first_event_apply() -> None:
    assert objects_are_equal(
        FirstEvent().apply(torch.tensor([[3.0, 1.0], [0.5, 2.0]])),
        (torch.tensor([1.0, 0.5]), torch.tensor([1, 0])),
    )


def test_first_event_infer() -> None:
    assert FirstEvent().infer(Var("float", (4, 3))) == (
        Var("float", (4,)),
        Var("int", (4,), categories=3),
    )

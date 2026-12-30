from __future__ import annotations

import torch
from coola.equality import objects_are_equal

from startorch.example.utils import make_examples

###################################
#     Tests for make_examples     #
###################################


def test_make_examples() -> None:
    data = make_examples(lambda n: {"a": torch.arange(n), "b": torch.zeros(n, 2)}, size=(2, 3))
    assert objects_are_equal(data, {"a": torch.arange(6).view(2, 3), "b": torch.zeros(2, 3, 2)})

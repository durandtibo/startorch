from __future__ import annotations

import torch

from startorch.transformer.example import Linear

############################
#     Tests for Linear     #
############################


def test_linear_transform() -> None:
    data = {"x": torch.tensor([2.0]), "a": torch.tensor([3.0]), "b": torch.tensor([1.0])}
    out = Linear(value="x", slope="a", intercept="b", output="y").transform(data)
    assert torch.equal(out["y"], torch.tensor([7.0]))

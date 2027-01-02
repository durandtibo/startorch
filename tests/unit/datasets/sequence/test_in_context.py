from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.datasets.sequence import in_context_regression

#########################################
#     Tests for in_context_regression     #
#########################################


def test_in_context_regression_shapes() -> None:
    batch = in_context_regression(feature_size=3).sample(2, sizes={"row": 5}, rng=1)
    assert {key: value.shape for key, value in batch.items()} == {
        "feature": (2, 5, 3),
        "target": (2, 5),
        "weights": (2, 3),
    }


def test_in_context_regression_target() -> None:
    batch = in_context_regression(feature_size=4, noise_std=0.0).sample(3, sizes={"row": 6}, rng=1)
    expected = (batch["feature"] * batch["weights"].unsqueeze(1)).sum(dim=-1) / 2.0
    assert objects_are_allclose(batch["target"], expected)


def test_in_context_regression_weights_differ() -> None:
    weights = in_context_regression().sample(2, sizes={"row": 3}, rng=1)["weights"]
    assert not torch.equal(weights[0], weights[1])


def test_in_context_regression_log_prob() -> None:
    dataset = in_context_regression()
    batch = dataset.sample(4, sizes={"row": 5}, rng=1)
    assert torch.isfinite(dataset.log_prob(batch)).all()


@pytest.mark.parametrize(("name", "value"), [("feature_size", 0), ("noise_std", -1.0)])
def test_in_context_regression_incorrect_argument(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        in_context_regression(**{name: value})

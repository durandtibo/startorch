from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import Model
from startorch.corruptions import label_noise
from startorch.laws import Categorical

#################################
#     Tests for label_noise     #
#################################


def sample(value: object, num_classes: int, rate: float, **kwargs: object) -> dict:
    noisy, clean = label_noise(value, num_classes, rate, **kwargs)
    return Model({"noisy": noisy, "clean": clean}).sample(1000, rng=1)


def test_label_noise_rate_0() -> None:
    batch = sample(Categorical(torch.ones(3)), num_classes=3, rate=0.0)
    assert objects_are_equal(batch["noisy"], batch["clean"])


def test_label_noise_rate_1_changes_all() -> None:
    batch = sample(Categorical(torch.ones(5)), num_classes=5, rate=1.0)
    assert torch.all(batch["noisy"] != batch["clean"])


def test_label_noise_rate() -> None:
    batch = sample(Categorical(torch.ones(4)), num_classes=4, rate=0.2)
    assert (batch["noisy"] != batch["clean"]).float().mean().item() == pytest.approx(0.2, abs=0.04)


def test_label_noise_explicit_mask() -> None:
    noisy, _ = label_noise(
        torch.tensor([0, -1]), num_classes=2, rate=1.0, mask=torch.tensor([True, False])
    )
    model = Model({"noisy": noisy})
    assert model.schema["noisy"].categories == 2


def test_label_noise_too_many_categories() -> None:
    noisy, _ = label_noise(Categorical(torch.ones(3)), num_classes=2, rate=0.5)
    with pytest.raises(ValueError, match=r"at most 2 categories"):
        Model({"noisy": noisy})


def test_label_noise_incorrect_rate() -> None:
    with pytest.raises(ValueError, match=r"rate"):
        label_noise("y", num_classes=2, rate=2.0)


def test_label_noise_incorrect_num_classes() -> None:
    with pytest.raises(ValueError, match=r"num_classes"):
        label_noise("y", num_classes=1, rate=0.5)

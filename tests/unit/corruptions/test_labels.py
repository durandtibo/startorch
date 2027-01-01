from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch import Model
from startorch.corruptions import class_conditional_label_noise, label_noise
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


###################################################
#     Tests for class_conditional_label_noise     #
###################################################

TRANSITION = [[1.0, 0.0, 0.0], [0.0, 1.0, 1.0], [3.0, 0.0, 1.0]]


def noisy_of(label: int) -> torch.Tensor:
    noisy, _ = class_conditional_label_noise(torch.tensor(label), TRANSITION)
    return noisy.sample(20000, rng=1)


@pytest.mark.parametrize(
    ("label", "expected"),
    [(0, [1.0, 0.0, 0.0]), (1, [0.0, 0.5, 0.5]), (2, [0.75, 0.0, 0.25])],
)
def test_class_conditional_label_noise_frequencies(label: int, expected: list) -> None:
    frequencies = torch.bincount(noisy_of(label), minlength=3) / 20000
    assert objects_are_allclose(frequencies, torch.tensor(expected), atol=0.01)


def test_class_conditional_label_noise_keeps_the_clean_labels() -> None:
    noisy, clean = class_conditional_label_noise("y", TRANSITION)
    model = Model({"y": Categorical(torch.ones(3)), "noisy": noisy, "clean": clean})
    batch = model.sample(20, rng=1)
    assert objects_are_equal(batch["clean"], batch["y"])


def test_class_conditional_label_noise_categories() -> None:
    noisy, _ = class_conditional_label_noise(torch.tensor([0, 1]), TRANSITION)
    var = Model({"noisy": noisy}).schema["noisy"]
    assert (var.shape, var.categories) == ((2,), 3)


@pytest.mark.parametrize(
    ("transition", "message"),
    [
        ([[1.0]], r"at least 2 classes"),
        ([[1.0, 0.0]], r"square matrix"),
        ([1.0, 0.0], r"transition"),
        ([[1.0, -1.0], [0.0, 1.0]], r"non-negative"),
        ([[0.0, 0.0], [0.0, 1.0]], r"positive sum"),
        ([[float("nan"), 1.0], [0.0, 1.0]], r"transition"),
    ],
    ids=["one-class", "not-square", "vector", "negative", "zero-row", "nan"],
)
def test_class_conditional_label_noise_incorrect_transition(transition: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        class_conditional_label_noise(0, transition)

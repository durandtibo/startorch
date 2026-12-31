from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Model, Var
from startorch.laws import Bernoulli, Categorical, Permutation

#################################
#     Tests for Categorical     #
#################################


def test_categorical_sample_single_category() -> None:
    values = Categorical([0.0, 1.0, 0.0]).sample(3)
    assert objects_are_equal(values, torch.tensor([1, 1, 1]))


def test_categorical_sample_frequencies() -> None:
    values = Categorical([1.0, 3.0]).sample(10000, rng=1)
    assert values.float().mean().item() == pytest.approx(0.75, abs=0.02)


def test_categorical_sample_shape() -> None:
    assert Categorical(torch.ones(2, 3)).sample(5).shape == (5, 2)


def test_categorical_sample_declared_shape() -> None:
    assert Categorical(torch.ones(3), shape=(4,)).sample(5).shape == (5, 4)


def test_categorical_sample_weights_per_example() -> None:
    model = Model(
        {"w": torch.tensor([[1.0, 0.0], [0.0, 1.0]]), "c": Categorical("w")},
    )
    assert model.schema["c"] == Var("int", (2,), categories=2)
    assert objects_are_equal(model.sample(2)["c"], torch.tensor([[0, 1], [0, 1]]))


def test_categorical_infer() -> None:
    var = Categorical("w").infer({"weights": Var("float", (4, 3))})
    assert var == Var("int", (4,), categories=3)


def test_categorical_infer_no_category() -> None:
    with pytest.raises(ValueError, match=r"at least 1 category"):
        Categorical("w").infer({"weights": Var("float", (0,))})


def test_categorical_scalar_weights() -> None:
    with pytest.raises(ValueError, match=r"needs at least 1 dimension"):
        Categorical(1.0).sample(2)


def test_categorical_negative_weights() -> None:
    with pytest.raises(ValueError, match=r"`weights` values have to be greater or equal to 0"):
        Categorical([1.0, -1.0])


def test_categorical_zero_weights() -> None:
    with pytest.raises(ValueError, match=r"positive sum"):
        Categorical([0.0, 0.0])


def test_categorical_huge_weights() -> None:
    values = Categorical([0.0, 3e38, 3e38]).sample(100, rng=1)
    assert torch.all(values >= 1)


def test_categorical_noise() -> None:
    noise = Categorical([1.0]).noise(
        (3,), generator=torch.Generator().manual_seed(1), device=torch.device("cpu")
    )
    assert objects_are_equal(noise, torch.rand(3, generator=torch.Generator().manual_seed(1)))


def test_categorical_transform() -> None:
    values = Categorical([1.0]).transform(
        torch.tensor([0.1, 0.6]), torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    )
    assert objects_are_equal(values, torch.tensor([0, 1]))


def test_categorical_log_prob() -> None:
    values = Categorical([1.0]).log_prob(torch.tensor([1]), torch.tensor([[1.0, 3.0]]))
    # log(0.75)
    assert values.item() == pytest.approx(-0.2876821)


def test_categorical_configuration() -> None:
    law = Categorical([1.0, 1.0])
    assert repr(Categorical.resolve(law.to_config())) == repr(law)


###############################
#     Tests for Bernoulli     #
###############################


def test_bernoulli_sample() -> None:
    assert objects_are_equal(Bernoulli(prob=0.0).sample(3), torch.tensor([0, 0, 0]))


def test_bernoulli_infer() -> None:
    assert Bernoulli().infer({"prob": Var("float", (2,))}) == Var("int", (2,), categories=2)


def test_bernoulli_noise() -> None:
    noise = Bernoulli().noise(
        (3,), generator=torch.Generator().manual_seed(1), device=torch.device("cpu")
    )
    assert objects_are_equal(noise, torch.rand(3, generator=torch.Generator().manual_seed(1)))


def test_bernoulli_transform() -> None:
    values = Bernoulli().transform(torch.tensor([0.1, 0.9]), torch.tensor(0.5))
    assert objects_are_equal(values, torch.tensor([1, 0]))


def test_bernoulli_log_prob() -> None:
    value = Bernoulli().log_prob(torch.tensor(1), torch.tensor(0.25))
    assert value.item() == pytest.approx(-1.3862944)


def test_bernoulli_incorrect_prob() -> None:
    with pytest.raises(ValueError, match=r"`prob`"):
        Bernoulli(prob=2.0)


#################################
#     Tests for Permutation     #
#################################


def test_permutation_sample_rows_and_columns() -> None:
    values = Permutation(size=4).sample(5, rng=1)
    assert objects_are_equal(values.sum(dim=1) * values.sum(dim=2), torch.ones(5, 4))


def test_permutation_sample_shape() -> None:
    assert Permutation(size=2, shape=(3,)).sample(4).shape == (4, 3, 2, 2)


def test_permutation_core_shape() -> None:
    assert Permutation(size=3).core_shape({}) == (3, 3)


def test_permutation_noise() -> None:
    noise = Permutation(size=3).noise(
        (2, 3, 3), generator=torch.Generator(), device=torch.device("cpu")
    )
    assert noise.shape == (2, 3)


def test_permutation_transform() -> None:
    values = Permutation(size=2).transform(torch.tensor([0.9, 0.1]))
    assert objects_are_equal(values, torch.tensor([[0.0, 1.0], [1.0, 0.0]]))


def test_permutation_incorrect_size_type() -> None:
    with pytest.raises(TypeError, match=r"size"):
        Permutation(size=2.0)


def test_permutation_incorrect_size() -> None:
    with pytest.raises(ValueError, match=r"size"):
        Permutation(size=0)

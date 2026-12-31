from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Model, Var
from startorch.laws import AsinhUniform, Integer, LogUniform, Uniform

#############################
#     Tests for Uniform     #
#############################


def test_uniform_repr() -> None:
    assert repr(Uniform()) == "Uniform(low=0.0, high=1.0, shape=None, time=False)"


def test_uniform_sample_range() -> None:
    values = Uniform(2.0, 3.0).sample(1000, rng=1)
    assert torch.all((values >= 2.0) & (values < 3.0))


def test_uniform_sample_same_bounds() -> None:
    assert objects_are_equal(Uniform(2.0, 2.0).sample(3), torch.full((3,), 2.0))


def test_uniform_noise() -> None:
    noise = Uniform().noise(
        (3,), generator=torch.Generator().manual_seed(1), device=torch.device("cpu")
    )
    assert objects_are_equal(noise, torch.rand(3, generator=torch.Generator().manual_seed(1)))


def test_uniform_transform() -> None:
    values = Uniform().transform(torch.tensor([0.0, 0.5]), torch.tensor(1.0), torch.tensor(3.0))
    assert objects_are_equal(values, torch.tensor([1.0, 2.0]))


def test_uniform_log_prob() -> None:
    values = Uniform().log_prob(torch.tensor([1.0, 4.0]), torch.tensor(0.0), torch.tensor(2.0))
    assert objects_are_equal(values, torch.tensor([-math.log(2.0), -math.inf]))


def test_uniform_incorrect_order() -> None:
    with pytest.raises(ValueError, match=r"`low` has to be lower or equal to `high`"):
        Uniform(2.0, 1.0)


def test_uniform_infinite_width() -> None:
    with pytest.raises(ValueError, match=r"`high - low` has to be finite"):
        Uniform(-3e38, 3e38)


def test_uniform_incorrect_generated_order() -> None:
    model = Model({"low": 2.0, "y": Uniform(low="low")})
    with pytest.raises(ValueError, match=r"`low` has to be lower or equal to `high`"):
        model.sample(2)


################################
#     Tests for LogUniform     #
################################


def test_log_uniform_sample_range() -> None:
    values = LogUniform(1.0, 100.0).sample(1000, rng=1)
    assert torch.all((values >= 1.0) & (values <= 100.0))


def test_log_uniform_log_prob() -> None:
    value = LogUniform(1.0, 2.0).log_prob(torch.tensor(2.0), torch.tensor(1.0), torch.tensor(4.0))
    assert value.item() == pytest.approx(-1.0197808)


def test_log_uniform_log_prob_outside() -> None:
    value = LogUniform(1.0, 2.0).log_prob(torch.tensor(8.0), torch.tensor(1.0), torch.tensor(4.0))
    assert value.item() == pytest.approx(-math.inf)


def test_log_uniform_incorrect_low() -> None:
    with pytest.raises(ValueError, match=r"`low` values have to be greater than 0"):
        LogUniform(0.0, 1.0)


def test_log_uniform_incorrect_order() -> None:
    with pytest.raises(ValueError, match=r"lower or equal"):
        LogUniform(2.0, 1.0)


##################################
#     Tests for AsinhUniform     #
##################################


def test_asinh_uniform_sample_range() -> None:
    values = AsinhUniform(-5.0, 5.0).sample(1000, rng=1)
    assert torch.all((values >= -5.0) & (values <= 5.0))


def test_asinh_uniform_log_prob() -> None:
    value = AsinhUniform(0.0, 1.0).log_prob(
        torch.tensor(0.0), torch.tensor(-1.0), torch.tensor(1.0)
    )
    assert value.item() == pytest.approx(-0.5668735)


def test_asinh_uniform_log_prob_outside() -> None:
    value = AsinhUniform(0.0, 1.0).log_prob(
        torch.tensor(3.0), torch.tensor(-1.0), torch.tensor(1.0)
    )
    assert value.item() == pytest.approx(-math.inf)


def test_asinh_uniform_incorrect_order() -> None:
    with pytest.raises(ValueError, match=r"lower or equal"):
        AsinhUniform(2.0, 1.0)


#############################
#     Tests for Integer     #
#############################


def test_integer_sample_values() -> None:
    values = Integer(2, 5).sample(1000, rng=1)
    assert objects_are_equal(values.unique(), torch.tensor([2, 3, 4]))


def test_integer_sample_large_bounds() -> None:
    assert objects_are_equal(Integer(2**53, 2**53 + 1).sample(2), torch.tensor([2**53, 2**53]))


def test_integer_sample_generated_bounds() -> None:
    assert Integer(Integer(3, 4), 5).sample(100, rng=1).max().item() == 4


def test_integer_infer() -> None:
    assert Integer(0, 2).infer({"low": Var("int"), "high": Var("int")}) == Var("int")


def test_integer_cast() -> None:
    value = torch.tensor(1)
    assert Integer(0, 2).cast(value) is value


def test_integer_transform() -> None:
    values = Integer(0, 2).transform(torch.tensor([0.1, 0.9]), torch.tensor(2), torch.tensor(4))
    assert objects_are_equal(values, torch.tensor([2, 3]))


def test_integer_log_prob() -> None:
    value = Integer(0, 2).log_prob(torch.tensor(1), torch.tensor(0), torch.tensor(4))
    assert value.item() == pytest.approx(-1.3862944)


def test_integer_log_prob_high() -> None:
    value = Integer(0, 2).log_prob(torch.tensor(4), torch.tensor(0), torch.tensor(4))
    assert value.item() == pytest.approx(-math.inf)


def test_integer_non_integer_bound() -> None:
    with pytest.raises(ValueError, match=r"have to be integers"):
        Integer(0.5, 2)


def test_integer_empty_range() -> None:
    with pytest.raises(ValueError, match=r"lower than `high`"):
        Integer(2, 2)


def test_integer_too_wide() -> None:
    with pytest.raises(ValueError, match=r"at most 2"):
        Integer(0, 2**54)

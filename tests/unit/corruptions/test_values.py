from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import Model
from startorch.corruptions import (
    block_missing,
    irregular_sampling,
    mask_square,
    missing_at_random,
    missing_not_at_random,
    missing_values,
    outliers,
)
from startorch.laws import Normal
from startorch.processes import Arange


def sample(values: object, flags: object, *, num_examples: int = 100, **kwargs: int) -> dict:
    return Model({"x": values, "flags": flags}).sample(num_examples, rng=1, **kwargs)


####################################
#     Tests for missing_values     #
####################################


def test_missing_values_all_missing() -> None:
    batch = sample(*missing_values(torch.ones(3), rate=1.0), num_examples=2)
    assert objects_are_equal(
        batch,
        {"x": torch.full((2, 3), math.nan), "flags": torch.ones(2, 3, dtype=torch.bool)},
        equal_nan=True,
    )


def test_missing_values_none_missing() -> None:
    batch = sample(*missing_values(torch.ones(3), rate=0.0), num_examples=2)
    assert objects_are_equal(
        batch, {"x": torch.ones(2, 3), "flags": torch.zeros(2, 3, dtype=torch.bool)}
    )


def test_missing_values_flags_match_values() -> None:
    batch = sample(*missing_values(Normal(shape=(4,)), rate=0.5))
    assert objects_are_equal(batch["x"].isnan(), batch["flags"])


def test_missing_values_rate() -> None:
    batch = sample(*missing_values(0.0, rate=0.3), num_examples=10000)
    assert batch["flags"].float().mean().item() == pytest.approx(0.3, abs=0.02)


def test_missing_values_are_independent() -> None:
    op = missing_values(0.0, rate=0.5)[1]
    other = missing_values(0.0, rate=0.5)[1]
    batch = sample(op, other)
    assert not torch.equal(batch["x"], batch["flags"])


def test_missing_values_integer_value() -> None:
    values, _ = missing_values(1, rate=0.5)
    with pytest.raises(TypeError, match=r"have to be floating"):
        Model({"x": values})


def test_missing_values_incorrect_rate() -> None:
    with pytest.raises(ValueError, match=r"rate"):
        missing_values("x", rate=2.0)


###################################
#     Tests for block_missing     #
###################################


def test_block_missing_one_block() -> None:
    batch = sample(
        *block_missing(Normal(axes="time"), num_blocks=1, length=3),
        num_examples=50,
        sizes={"time": 10},
    )
    assert batch["flags"].sum(dim=1).tolist() == [3] * 50


def test_block_missing_flags_match_values() -> None:
    batch = sample(
        *block_missing(Normal(shape=(3,), axes="time"), num_blocks=2, length=2), sizes={"time": 10}
    )
    assert objects_are_equal(batch["x"].isnan(), batch["flags"])


def test_block_missing_reaches_both_ends() -> None:
    batch = sample(*block_missing(Normal(axes="time"), num_blocks=1, length=2), sizes={"time": 5})
    assert batch["flags"].any(dim=0).tolist() == [True] * 5


def test_block_missing_no_time() -> None:
    values, _ = block_missing(Normal(shape=(3,)), num_blocks=1, length=2)
    with pytest.raises(ValueError, match=r"needs a 'time' axis"):
        Model({"x": values})


def test_block_missing_incorrect_length() -> None:
    with pytest.raises(ValueError, match=r"length"):
        block_missing("x", num_blocks=1, length=0)


##############################
#     Tests for outliers     #
##############################


def test_outliers_magnitude() -> None:
    batch = sample(*outliers(0.0, rate=1.0, scale=5.0), num_examples=1000)
    error = batch["x"].abs()
    assert torch.all((error >= 5.0) & (error <= 10.0))


def test_outliers_both_signs() -> None:
    batch = sample(*outliers(0.0, rate=1.0, scale=5.0))
    assert batch["x"].sign().unique().tolist() == [-1.0, 1.0]


def test_outliers_flags_match_values() -> None:
    batch = sample(*outliers(torch.ones(4), rate=0.5, scale=5.0))
    assert objects_are_equal(batch["x"] != 1.0, batch["flags"])


def test_outliers_incorrect_rate() -> None:
    with pytest.raises(ValueError, match=r"rate"):
        outliers("x", rate=2.0, scale=1.0)


def test_outliers_incorrect_scale() -> None:
    with pytest.raises(ValueError, match=r"scale"):
        outliers("x", rate=0.5, scale=-1.0)


#################################
#     Tests for mask_square     #
#################################


def test_mask_square_rows_and_columns() -> None:
    values = mask_square(torch.ones(5, 5), num_mask=2).sample(10, rng=1)
    assert objects_are_equal(
        (values.sum(dim=1), values.sum(dim=2)), (torch.full((10, 5), 3.0),) * 2
    )


def test_mask_square_independent_masks() -> None:
    values = mask_square(torch.ones(2, 8, 8), num_mask=4).sample(1, rng=1)
    assert not torch.equal(values[0, 0], values[0, 1])


def test_mask_square_not_square() -> None:
    expr = mask_square(torch.ones(3, 4), num_mask=1)
    with pytest.raises(ValueError, match=r"needs square matrices"):
        Model({"x": expr})


def test_mask_square_incorrect_num_mask() -> None:
    with pytest.raises(ValueError, match=r"num_mask"):
        mask_square("x", num_mask=-1)


########################################
#     Tests for irregular_sampling     #
########################################


def irregular(prob: float, *, length: int = 30) -> dict:
    values, steps, observed = irregular_sampling("t", prob=prob)
    model = Model({"t": Arange(), "values": values, "steps": steps, "observed": observed})
    return model.sample(100, sizes={"time": length}, rng=1)


def test_irregular_sampling_all_steps() -> None:
    values, steps, observed = irregular_sampling(torch.tensor([5.0, 6.0]), prob=1.0)
    with pytest.raises(ValueError, match=r"needs a 'time' axis"):
        Model({"values": values, "steps": steps, "observed": observed})


def test_irregular_sampling_values_match_steps() -> None:
    batch = irregular(0.5)
    mask = batch["observed"]
    assert objects_are_equal(batch["values"][mask], batch["steps"][mask])


def test_irregular_sampling_steps_increase_before_padding() -> None:
    batch = irregular(0.5)
    steps, mask = batch["steps"], batch["observed"]
    assert bool(((steps[:, 1:] > steps[:, :-1]) | ~mask[:, 1:]).all())


def test_irregular_sampling_mask_is_at_the_end() -> None:
    mask = irregular(0.5)["observed"]
    assert bool((mask[:, :-1] | ~mask[:, 1:]).all())


def test_irregular_sampling_fraction() -> None:
    mask = irregular(0.25, length=200)["observed"]
    assert mask.float().mean().item() == pytest.approx(0.25, abs=0.01)


def test_irregular_sampling_no_step() -> None:
    assert not irregular(0.0)["observed"].any()


def test_irregular_sampling_features() -> None:
    values, steps, _ = irregular_sampling(Normal(shape=(3,), axes="time"))
    batch = Model({"values": values, "steps": steps}).sample(2, sizes={"time": 5}, rng=1)
    assert (batch["values"].shape, batch["steps"].shape) == ((2, 5, 3), (2, 5))


@pytest.mark.parametrize("prob", [-0.1, 1.1])
def test_irregular_sampling_incorrect_prob(prob: float) -> None:
    with pytest.raises(ValueError, match=r"prob"):
        irregular_sampling("x", prob=prob)


#######################################
#     Tests for missing_at_random     #
#######################################


def missing_rate(driver: float, **kwargs: float) -> float:
    _, missing = missing_at_random(torch.zeros(1), torch.tensor(driver), **kwargs)
    return missing.sample(20000, rng=1).double().mean().item()


@pytest.mark.parametrize(
    ("driver", "kwargs", "expected"),
    [
        (0.0, {}, 0.5),
        # sigmoid(2)
        (1.0, {"slope": 2.0}, 0.8807970779778825),
        (5.0, {"slope": 0.0, "bias": -2.0}, 0.11920292202211755),
    ],
)
def test_missing_at_random_rate(driver: float, kwargs: dict, expected: float) -> None:
    assert missing_rate(driver, **kwargs) == pytest.approx(expected, abs=0.01)


def test_missing_at_random_values() -> None:
    values, missing = missing_at_random("x", 0.0)
    model = Model({"x": Normal(shape=(3,)), "y": values, "missing": missing})
    batch = model.sample(50, rng=1)
    assert torch.equal(batch["y"].isnan(), batch["missing"])


def test_missing_at_random_driver_of_each_element() -> None:
    values, _ = missing_at_random(torch.zeros(2), torch.tensor([-1.0, 1.0]), slope=100.0)
    assert values.sample(1).isnan().tolist() == [[False, True]]


@pytest.mark.parametrize("name", ["slope", "bias"])
def test_missing_at_random_incorrect_argument(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        missing_at_random(0.0, 0.0, **{name: float("inf")})


###########################################
#     Tests for missing_not_at_random     #
###########################################


def test_missing_not_at_random_biases_the_observed_values() -> None:
    values, _ = missing_not_at_random(Normal(), slope=3.0)
    sample = values.sample(20000, rng=1)
    assert sample[~sample.isnan()].mean().item() < -0.5


def test_missing_not_at_random_depends_on_the_value() -> None:
    values, _ = missing_not_at_random(torch.tensor([-1.0, 1.0]), slope=100.0)
    assert values.sample(1).isnan().tolist() == [[False, True]]

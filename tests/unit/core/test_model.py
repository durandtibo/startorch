from __future__ import annotations

import copy
import pickle

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch import Model
from startorch.core import Var
from startorch.core.expr import make_context
from startorch.core.model import _describe, _find_references, _sort_variables, _validate_outputs
from startorch.laws import Categorical, Normal, Uniform
from startorch.op import Sort

###########################
#     Tests for Model     #
###########################


def make_model() -> Model:
    return Model({"y": Normal(mean="x", std="s"), "x": Normal(shape=(3,)), "s": 0.5})


def test_model_sample_shapes() -> None:
    batch = make_model().sample(4, rng=1)
    assert {key: tuple(value.shape) for key, value in batch.items()} == {
        "y": (4, 3),
        "x": (4, 3),
        "s": (4,),
    }


def test_model_sample_output_values() -> None:
    batch = Model({"a": 1.0, "b": "a"}).sample(2)
    assert objects_are_equal(batch, {"a": torch.ones(2), "b": torch.ones(2)})


def test_model_sample_outputs() -> None:
    batch = Model({"a": 1.0, "b": 2.0, "c": "a"}, outputs=["c", "b"]).sample(1)
    assert list(batch) == ["c", "b"]


def test_model_sample_reference_has_its_own_tensor() -> None:
    batch = Model({"a": 1.0, "b": "a"}).sample(2)
    batch["b"].add_(1.0)
    assert objects_are_equal(batch["a"], torch.ones(2))


def test_model_sample_conditional_on_examples() -> None:
    batch = Model({"m": Uniform(), "y": Normal(mean="m", std=1e-6, shape=(2,))}).sample(3, rng=1)
    assert torch.allclose(batch["y"], batch["m"].unsqueeze(1).expand(3, 2), atol=1e-4)


def test_model_sample_adding_a_variable_keeps_the_others() -> None:
    first = Model({"a": Normal()}).sample(3, rng=1)
    second = Model({"b": Normal(), "a": Normal()}).sample(3, rng=1)
    assert objects_are_equal(first["a"], second["a"])


def test_model_sample_shares_noise_when_a_parent_changes() -> None:
    first = Model({"m": 0.0, "y": Normal(mean="m")}).sample(3, rng=1)
    second = Model({"m": 2.0, "y": Normal(mean="m")}).sample(3, rng=1)
    assert torch.allclose(second["y"] - first["y"], torch.full((3,), 2.0))


def test_model_sample_same_seed() -> None:
    model = make_model()
    assert objects_are_equal(model.sample(4, rng=1), model.sample(4, rng=1))


def test_model_sample_torch_generator() -> None:
    model = make_model()
    assert objects_are_equal(
        model.sample(4, rng=make_torch_generator(1)), model.sample(4, rng=make_torch_generator(1))
    )


def test_model_sample_zero_examples() -> None:
    assert make_model().sample(0)["y"].shape == (0, 3)


def test_model_sample_negative_num_examples() -> None:
    with pytest.raises(ValueError, match=r"non-negative"):
        make_model().sample(-1)


def test_model_sample_incorrect_generated_parameter() -> None:
    model = Model({"s": -1.0, "y": Normal(std="s")})
    with pytest.raises(ValueError, match=r"`std` values have to be greater than 0"):
        model.sample(2)


def test_model_schema() -> None:
    model = Model({"c": Categorical(torch.ones(3)), "x": Normal(shape=(2,))})
    assert model.schema == {"c": Var("int", (), categories=3), "x": Var("float", (2,))}


def test_model_schema_outputs() -> None:
    model = Model({"a": 1.0, "b": 2}, outputs=["b"])
    assert model.schema == {"b": Var("int")}


def test_model_schema_is_a_copy() -> None:
    model = Model({"a": 1.0})
    model.schema.clear()
    assert model.schema == {"a": Var("float")}


def test_model_configuration() -> None:
    model = Model(
        {"x": Normal(shape=(2,)), "y": Normal(mean="x"), "c": Categorical([1.0, 2.0])},
        outputs=["y", "c"],
    )
    resolved = Model.resolve(model.to_config())
    assert objects_are_equal(resolved.sample(3, rng=1), model.sample(3, rng=1))


def test_model_resolve_config_of_short_values() -> None:
    model = Model.resolve(
        {"_target_": "startorch.Model", "variables": {"a": 1.0, "b": "a", "c": [1.0, 2.0]}}
    )
    assert model.schema == {"a": Var("float"), "b": Var("float"), "c": Var("float", (2,))}


@pytest.mark.parametrize("variables", [[1.0], None])
def test_model_incorrect_variables(variables: object) -> None:
    with pytest.raises(TypeError, match=r"variables"):
        Model(variables)


def test_model_no_variable() -> None:
    with pytest.raises(ValueError, match=r"variables"):
        Model({})


def test_model_incorrect_name() -> None:
    with pytest.raises(TypeError, match=r"name"):
        Model({1: 1.0})


def test_model_incorrect_value() -> None:
    with pytest.raises(TypeError, match=r"Expr"):
        Model({"a": None})


def test_model_unknown_reference() -> None:
    with pytest.raises(ValueError, match=r"'y' reads 'x'"):
        Model({"y": Normal(mean="x")})


def test_model_cycle() -> None:
    with pytest.raises(ValueError, match=r"cycle"):
        Model({"a": Normal(mean="b"), "b": Normal(mean="a")})


def test_model_self_reference() -> None:
    with pytest.raises(ValueError, match=r"cycle"):
        Model({"a": Normal(mean="a")})


def test_model_incompatible_shapes() -> None:
    with pytest.raises(ValueError, match=r"cannot be broadcast"):
        Model({"a": Normal(shape=(2,)), "b": Normal(mean="a", shape=(3,))})


#######################################
#     Tests for private functions     #
#######################################


def test_validate_outputs() -> None:
    assert _validate_outputs(["b"], {"b": Uniform()}) == ("b",)


def test_validate_outputs_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"outputs"):
        _validate_outputs("a", {"a": Uniform()})


def test_validate_outputs_empty() -> None:
    with pytest.raises(ValueError, match=r"outputs"):
        _validate_outputs([], {"a": Uniform()})


def test_validate_outputs_unknown() -> None:
    with pytest.raises(ValueError, match=r"Unknown outputs: \['b'\]"):
        _validate_outputs(["b"], {"a": Uniform()})


def test_validate_outputs_repeated() -> None:
    with pytest.raises(ValueError, match=r"have to be different"):
        _validate_outputs(["a", "a"], {"a": Uniform()})


def test_find_references() -> None:
    assert _find_references(Normal(mean="x", std=Uniform(low="y", high="x"))) == ["x", "y", "x"]


def test_sort_variables() -> None:
    variables = make_model()._variables
    assert _sort_variables(variables) == ["x", "s", "y"]


def make_series_model() -> Model:
    return Model({"loc": 1.0, "x": Uniform("loc", 2.0, time=True)})


def test_model_sample_length() -> None:
    batch = make_series_model().sample(2, length=3)
    assert {key: tuple(value.shape) for key, value in batch.items()} == {
        "loc": (2,),
        "x": (2, 3),
    }


def test_model_sample_hidden_time_variable_needs_length() -> None:
    model = Model({"x": Normal(time=True), "y": 1.0}, outputs=["y"])
    with pytest.raises(ValueError, match=r"`length` is required"):
        model.sample(2)


def test_model_sample_min_length_padding_is_zero() -> None:
    batch = make_series_model().sample(20, length=4, min_length=1, rng=1)
    assert objects_are_equal(batch["x"] != 0, batch["mask"])


def test_model_sample_min_length_keeps_static_values() -> None:
    batch = make_series_model().sample(3, length=4, min_length=0, rng=1)
    assert objects_are_equal(batch["loc"], torch.ones(3))


def test_model_sample_min_length_range() -> None:
    lengths = make_series_model().sample(200, length=4, min_length=2, rng=1)["mask"].sum(dim=1)
    assert objects_are_equal(lengths.unique(), torch.tensor([2, 3, 4]))


def test_model_sample_min_length_without_time() -> None:
    with pytest.raises(ValueError, match=r"no variable has a time axis"):
        Model({"x": Normal()}).sample(2, min_length=1)


def test_model_sample_min_length_too_large() -> None:
    with pytest.raises(ValueError, match=r"min_length"):
        make_series_model().sample(2, length=3, min_length=4)


def test_model_sample_min_length_with_mask_variable() -> None:
    model = Model({"mask": Normal(time=True)})
    with pytest.raises(ValueError, match=r"already a variable"):
        model.sample(2, length=3, min_length=1)


def test_model_sample_mask() -> None:
    model = make_series_model()
    context = make_context(3, length=2, rng=1, device="cpu")
    assert objects_are_equal(model._sample_mask(2, context), torch.ones(3, 2, dtype=torch.bool))


def test_model_sample_min_length_is_given_to_non_causal_operations() -> None:
    model = Model({"x": Sort(descending=True)(Uniform(1.0, 2.0, time=True))})
    batch = model.sample(20, length=4, min_length=1, rng=1)
    assert objects_are_equal(batch["x"] != 0, batch["mask"])


@pytest.mark.parametrize(("time", "expected"), [(False, False), (True, True)])
def test_model_has_time(time: bool, expected: bool) -> None:
    assert Model({"x": Normal(time=time)}).has_time is expected


def test_model_sample_after_pickle() -> None:
    model = Model({"x": Normal(), "y": Normal(mean="x")})
    loaded = pickle.loads(pickle.dumps(model))  # noqa: S301
    assert objects_are_equal(loaded.sample(3, rng=1), model.sample(3, rng=1))


def test_model_sample_after_deepcopy() -> None:
    model = Model({"x": Normal()})
    assert objects_are_equal(copy.deepcopy(model).sample(3, rng=1), model.sample(3, rng=1))


def test_describe() -> None:
    x = Normal(shape=(2,))
    descriptions, schema = _describe({"x": x}, ["x"])
    assert (descriptions["x"][id(x)], schema) == (Var("float", (2,)), {"x": Var("float", (2,))})

from __future__ import annotations

import copy
import json
import math
import pickle
from dataclasses import replace

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.random import make_torch_generator

from startorch import Model
from startorch.core import Constant, Expr, Ref, Stream, Var
from startorch.core.expr import Context, make_context
from startorch.core.keys import Keys
from startorch.core.model import (
    Particles,
    _apply_masks,
    _as_kind,
    _as_variable,
    _assign_model_paths,
    _check_mask,
    _check_name,
    _compile,
    _differs,
    _expand,
    _flatten,
    _has_density,
    _make_intervention,
    _place,
    _read_versions,
    _validate_outputs,
    mask_name,
    split_sizes,
)
from startorch.corruptions import missing_values
from startorch.laws import (
    Bernoulli,
    Categorical,
    Integer,
    Mixture,
    Normal,
    Permutation,
    Poisson,
    Uniform,
)
from startorch.ops import Cast, Concat, Cumsum, Exp, Log, Quantize, Sort
from startorch.processes import Arange, Periodic, Scan, prev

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


def make_series_model() -> Model:
    return Model({"loc": 1.0, "x": Uniform("loc", 2.0, axes="time")})


def test_model_sample_length() -> None:
    batch = make_series_model().sample(2, sizes={"time": 3})
    assert {key: tuple(value.shape) for key, value in batch.items()} == {
        "loc": (2,),
        "x": (2, 3),
    }


def test_model_sample_hidden_time_variable_needs_length() -> None:
    model = Model({"x": Normal(axes="time"), "y": 1.0}, outputs=["y"])
    with pytest.raises(ValueError, match=r"is required"):
        model.sample(2)


def test_model_sample_min_length_padding_is_zero() -> None:
    batch = make_series_model().sample(20, sizes={"time": (1, 4)}, rng=1)
    assert objects_are_equal(batch["x"] != 0, batch["time_mask"])


def test_model_sample_min_length_keeps_static_values() -> None:
    batch = make_series_model().sample(3, sizes={"time": (0, 4)}, rng=1)
    assert objects_are_equal(batch["loc"], torch.ones(3))


def test_model_sample_min_length_range() -> None:
    lengths = make_series_model().sample(200, sizes={"time": (2, 4)}, rng=1)["time_mask"].sum(dim=1)
    assert objects_are_equal(lengths.unique(), torch.tensor([2, 3, 4]))


def test_model_sample_variable_size_without_axis() -> None:
    with pytest.raises(ValueError, match=r"no value has such an axis"):
        Model({"x": Normal()}).sample(2, sizes={"time": (1, 2)})


def test_model_sample_minimum_size_too_large() -> None:
    with pytest.raises(ValueError, match=r"sizes\['time'\]"):
        make_series_model().sample(2, sizes={"time": (4, 3)})


def test_model_sample_variable_size_with_mask_variable() -> None:
    model = Model({"time_mask": Normal(axes="time")})
    with pytest.raises(ValueError, match=r"already a variable"):
        model.sample(2, sizes={"time": (1, 3)})


def test_model_sample_mask() -> None:
    model = make_series_model()
    context = make_context(3, sizes={"time": 2}, rng=1, device="cpu")
    mask = model._sample_mask("time", 2, context)
    assert objects_are_equal(mask, torch.ones(3, 2, dtype=torch.bool))


def test_model_sample_min_length_is_given_to_non_causal_operations() -> None:
    model = Model({"x": Sort(descending=True)(Uniform(1.0, 2.0, axes="time"))})
    batch = model.sample(20, sizes={"time": (1, 4)}, rng=1)
    assert objects_are_equal(batch["x"] != 0, batch["time_mask"])


@pytest.mark.parametrize(("axes", "expected"), [((), ()), ("time", ("time",))])
def test_model_axes(axes: object, expected: tuple[str, ...]) -> None:
    assert Model({"x": Normal(axes=axes)}).axes == expected


def test_model_sample_after_pickle() -> None:
    model = Model({"x": Normal(), "y": Normal(mean="x")})
    loaded = pickle.loads(pickle.dumps(model))  # noqa: S301
    assert objects_are_equal(loaded.sample(3, rng=1), model.sample(3, rng=1))


def test_model_sample_after_deepcopy() -> None:
    model = Model({"x": Normal()})
    assert objects_are_equal(copy.deepcopy(model).sample(3, rng=1), model.sample(3, rng=1))


##########################
#     Tests for keep     #
##########################


def test_model_sample_keep_all() -> None:
    model = Model({"z": Normal(), "x": Ref("z") * 2}, outputs=["x"])
    assert list(model.sample(2, rng=1, keep="all")) == ["z", "x"]


def test_model_sample_keep_all_does_not_change_outputs() -> None:
    model = Model({"z": Normal(), "x": Normal(mean="z")}, outputs=["x"])
    assert objects_are_equal(model.sample(4, rng=1, keep="all")["x"], model.sample(4, rng=1)["x"])


def test_model_sample_incorrect_keep() -> None:
    with pytest.raises(ValueError, match=r"`keep` has to be"):
        Model({"x": Normal()}).sample(1, keep="x")


########################
#     Tests for do     #
########################


def test_model_do_number() -> None:
    batch = Model({"x": Normal(shape=(2,))}).do(x=1).sample(2, rng=1)
    assert objects_are_equal(batch, {"x": torch.ones(2, 2)})


def test_model_do_tensor() -> None:
    batch = Model({"x": Normal(shape=(2,))}).do(x=torch.tensor([1.0, 2.0])).sample(1)
    assert batch["x"].tolist() == [[1.0, 2.0]]


def test_model_do_time_axis() -> None:
    batch = Model({"x": Normal(axes="time")}).do(x=1.0).sample(1, sizes={"time": 3})
    assert batch["x"].tolist() == [[1.0, 1.0, 1.0]]


def test_model_do_expression() -> None:
    batch = Model({"x": Normal()}).do(x=Uniform(2.0, 3.0)).sample(10, rng=1)
    assert bool((batch["x"] >= 2.0).all())


def test_model_do_changes_descendants_only() -> None:
    model = Model({"x": Normal(), "w": Normal(), "y": Normal(mean="x")})
    factual = model.sample(5, rng=7)
    counterfactual = model.do(x=1.0).sample(5, rng=7)
    assert objects_are_equal(counterfactual["w"], factual["w"])


def test_model_do_shares_the_noise() -> None:
    model = Model({"x": Normal(), "y": Normal(mean="x")})
    factual = model.sample(5, rng=7)
    counterfactual = model.do(x=1.0).sample(5, rng=7)
    assert torch.allclose(counterfactual["y"] - 1.0, factual["y"] - factual["x"])


def test_model_do_does_not_change_the_model() -> None:
    model = Model({"x": Normal()})
    expected = repr(model)
    model.do(x=1.0)
    assert repr(model) == expected


def test_model_do_removes_the_updates() -> None:
    model = Model({"x": Normal()}).update(x=Ref("x") + 10.0).do(x=1.0)
    assert model.sample(1)["x"].tolist() == [1.0]


def test_model_do_variable_of_an_update() -> None:
    model = Model({"x": Normal()}).update(y=Ref("x") * 2).do(y=1.0)
    assert model.sample(1, rng=1)["y"].tolist() == [1.0]


def test_model_do_no_value() -> None:
    with pytest.raises(ValueError, match=r"values"):
        Model({"x": Normal()}).do()


def test_model_do_unknown_variable() -> None:
    with pytest.raises(ValueError, match=r"Unknown variables"):
        Model({"x": Normal()}).do(y=1.0)


def test_model_do_other_kind() -> None:
    with pytest.raises(TypeError, match=r"has the kind 'int'"):
        Model({"x": Categorical(torch.ones(2))}).do(x=1.5)


def test_model_do_shape_does_not_fit() -> None:
    with pytest.raises(ValueError, match=r"does not fit"):
        Model({"x": Normal(shape=(2,))}).do(x=torch.ones(3))


def test_model_do_expression_of_another_shape() -> None:
    with pytest.raises(ValueError, match=r"has to keep its kind"):
        Model({"x": Normal(shape=(2,))}).do(x=Normal())


############################
#     Tests for update     #
############################


def test_model_update_reads_the_previous_value() -> None:
    model = Model({"x": Uniform()})
    expected = model.sample(5, rng=1)["x"] + 1.0
    assert torch.allclose(model.update(x=Ref("x") + 1.0).sample(5, rng=1)["x"], expected)


def test_model_update_is_seen_by_the_readers() -> None:
    model = Model({"x": Normal(), "y": Ref("x") * 2}).update(x=Constant(3.0))
    assert model.sample(1)["y"].tolist() == [6.0]


def test_model_update_twice() -> None:
    model = Model({"x": Constant(1.0)}).update(x=Ref("x") + 1).update(x=Ref("x") * 3)
    assert model.sample(1)["x"].tolist() == [6.0]


def test_model_update_is_simultaneous() -> None:
    model = Model({"a": Constant(1.0), "b": Constant(2.0)}).update(a=Ref("b"), b=Ref("a"))
    assert objects_are_equal(model.sample(1), {"a": torch.tensor([2.0]), "b": torch.tensor([1.0])})


def test_model_update_new_variable() -> None:
    model = Model({"x": Constant(1.0)}, outputs=["x"]).update(y=Ref("x") + 1)
    assert list(model.sample(1)) == ["x", "y"]


def test_model_update_several_outputs() -> None:
    values, flags = missing_values("x", rate=0.5)
    batch = Model({"x": Normal()}).update(x=values, missing=flags).sample(20, rng=1)
    assert torch.equal(batch["x"].isnan(), batch["missing"])


def test_model_update_schema() -> None:
    model = Model({"x": Categorical(torch.ones(2))}).update(x=Ref("x") * 0.5)
    assert model.schema["x"].kind == "float"


def test_model_update_configuration() -> None:
    model = Model({"x": Normal()}).update(x=Quantize(step=0.5)("x"))
    resolved = Model.resolve(model.to_config())
    assert objects_are_equal(resolved.sample(3, rng=1), model.sample(3, rng=1))


def test_model_update_no_variable() -> None:
    with pytest.raises(ValueError, match=r"variables"):
        Model({"x": Normal()}).update()


def test_model_update_unknown_name() -> None:
    with pytest.raises(ValueError, match=r"not a variable"):
        Model({"x": Normal()}).update(x=Ref("z"))


def test_model_update_cycle() -> None:
    with pytest.raises(ValueError, match=r"cycle"):
        Model({"x": Normal(), "y": Ref("x")}).update(x=Ref("y"))


def test_model_incorrect_updates() -> None:
    with pytest.raises(TypeError, match=r"updates"):
        Model({"x": Normal()}, updates={"x": 1.0})


def test_model_name_with_separator() -> None:
    with pytest.raises(ValueError, match=r"cannot contain '@'"):
        Model({"x@1": Normal()})


##############################
#     Tests for log_prob     #
##############################


def test_model_log_prob() -> None:
    model = Model({"x": Normal(), "y": Normal(mean="x")})
    values = {"x": torch.tensor([0.0]), "y": torch.tensor([1.0])}
    # -log(2 pi) - 0.5
    assert model.log_prob(values).item() == pytest.approx(-2.3378770664093453)


def test_model_log_prob_sums_the_event() -> None:
    model = Model({"x": Uniform(0.0, 2.0, shape=(3,))})
    # 3 * log(0.5)
    assert model.log_prob({"x": torch.ones(1, 3)}).tolist() == pytest.approx([-2.0794415416798357])


def test_model_log_prob_time_and_mask() -> None:
    model = Model({"x": Uniform(0.0, 2.0, axes="time")})
    values = {"x": torch.ones(1, 3), "time_mask": torch.tensor([[True, False, False]])}
    assert model.log_prob(values).tolist() == pytest.approx([-0.6931471805599453])


def test_model_log_prob_computes_deterministic_variables() -> None:
    model = Model({"x": Normal(), "m": Ref("x") * 2, "y": Normal(mean="m")})
    batch = model.sample(4, rng=1, keep="all")
    expected = model.log_prob(batch)
    del batch["m"]
    assert objects_are_equal(model.log_prob(batch), expected)


def test_model_log_prob_deterministic_value_adds_nothing() -> None:
    model = Model({"x": Constant(1.0)})
    assert model.log_prob({"x": torch.ones(2)}).tolist() == [0.0, 0.0]


@pytest.mark.parametrize("values", [{"x": torch.zeros(2)}, {"y": torch.zeros(2)}])
def test_model_log_prob_random_variable_not_a_law(values: dict) -> None:
    model = Model({"x": abs(Normal()), "y": Normal(mean="x")})
    with pytest.raises(NotImplementedError, match=r"'x' has no density: it is random"):
        model.log_prob(values)


def test_model_log_prob_value_not_tensor() -> None:
    with pytest.raises(TypeError, match=r"x must be an instance of .*Tensor"):
        Model({"x": Normal()}).log_prob({"x": [1.0]})


def test_model_log_prob_values_not_mapping() -> None:
    with pytest.raises(TypeError, match=r"values must be an instance of .*Mapping"):
        Model({"x": Normal()}).log_prob(torch.zeros(2))


def test_model_log_prob_missing_random_variable() -> None:
    model = Model({"x": Normal(), "y": Normal(mean="x")})
    with pytest.raises(ValueError, match=r"cannot compute 'x'"):
        model.log_prob({"y": torch.zeros(1)})


def test_model_log_prob_missing_time_variable() -> None:
    model = Model({"x": Normal(axes="time"), "y": Normal()})
    with pytest.raises(ValueError, match=r"axis 'time' is missing"):
        model.log_prob({"y": torch.zeros(1)})


def test_model_log_prob_no_value() -> None:
    with pytest.raises(ValueError, match=r"values"):
        Model({"x": Normal()}).log_prob({})


def test_model_log_prob_unknown_name() -> None:
    with pytest.raises(ValueError, match=r"Unknown variables"):
        Model({"x": Normal()}).log_prob({"z": torch.zeros(1)})


def test_model_log_prob_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"values of shape"):
        Model({"x": Normal(shape=(2,))}).log_prob({"x": torch.zeros(1, 3)})


@pytest.mark.parametrize(
    "variables",
    [{"x": Permutation(3)}, {"x": Normal(mean=Uniform())}, {"x": abs(Normal())}],
)
def test_model_log_prob_no_density(variables: dict) -> None:
    model = Model(variables)
    batch = model.sample(2, rng=1)
    with pytest.raises((NotImplementedError, ValueError), match=r"density|random"):
        model.log_prob(batch)


def test_model_log_prob_with_updates() -> None:
    model = Model({"x": Normal()}).update(x=Ref("x") + 2.0)
    value = torch.tensor([1.0])
    assert objects_are_allclose(model.log_prob({"x": value}), standard(value, 2.0))


def test_model_log_prob_with_update_without_density() -> None:
    model = Model({"x": Normal()}).update(x=abs(Ref("x")))
    with pytest.raises(NotImplementedError, match=r"is not a law"):
        model.log_prob({"x": torch.zeros(1)})


##################################
#     Tests for _build_nodes     #
##################################


########################################
#     Tests for _make_intervention     #
########################################


def test_make_intervention_expression() -> None:
    expr = Normal()
    assert _make_intervention(expr, Var("float"), "x") is expr


def test_make_intervention_number() -> None:
    constant = _make_intervention(2, Var("float", (2,), axes="time"), "x")
    assert repr(constant) == "Constant(value=tensor([2., 2.]), axes=('time',), categories=None)"


#####################################################
#     Tests for the categories and time of do()     #
#####################################################


def test_do_keeps_the_categories() -> None:
    model = Model({"x": Categorical(torch.ones(3))}).do(x=1)
    assert model.schema == {"x": Var("int", categories=3)}


@pytest.mark.parametrize("value", [-1, 3])
def test_do_not_a_category(value: int) -> None:
    with pytest.raises(ValueError, match=r"have to be categories in \[0, 3\)"):
        Model({"x": Categorical(torch.ones(3))}).do(x=value)


def test_do_expression_with_fewer_categories() -> None:
    model = Model({"x": Categorical(torch.ones(3))}).do(x=Categorical(torch.ones(2)))
    assert model.schema == {"x": Var("int", categories=2)}


@pytest.mark.parametrize("value", [Categorical(torch.ones(4)), Poisson(1.0)])
def test_do_expression_with_other_categories(value: Expr) -> None:
    with pytest.raises(ValueError, match=r"can have at most 3 categories"):
        Model({"x": Categorical(torch.ones(3))}).do(x=value)


@pytest.mark.parametrize(
    "model",
    [
        Model({"x": Normal(axes="time")}).do(x=1.0),
        Model({"x": Categorical(torch.ones(3))}).do(x=1),
    ],
)
def test_do_configuration_keeps_the_schema(model: Model) -> None:
    config = json.loads(json.dumps(model.to_config()))
    assert Model.resolve(config).schema == model.schema


def test_log_prob_of_value_without_enough_dimensions() -> None:
    with pytest.raises(ValueError, match=r"'x' has to have 2 dimension"):
        Model({"x": Normal(axes="time")}).log_prob({"x": torch.zeros(3)})


def test_log_prob_of_scalar() -> None:
    with pytest.raises(ValueError, match=r"'x' has to have 1 dimension"):
        Model({"x": Normal()}).log_prob({"x": torch.tensor(0.0)})


def test_log_prob_incorrect_mask_shape() -> None:
    values = {"x": torch.zeros(2, 3), "time_mask": torch.ones(2, 4, dtype=torch.bool)}
    with pytest.raises(ValueError, match=r"has to have the shape \(2, 3\)"):
        Model({"x": Normal(axes="time")}).log_prob(values)


def test_log_prob_variable_named_mask() -> None:
    model = Model({"x": Constant(0.0), "mask": Bernoulli(0.5)})
    values = {"x": torch.zeros(2), "mask": torch.ones(2, dtype=torch.int64)}
    # log(0.5)
    assert torch.allclose(model.log_prob(values), torch.full((2,), -0.6931471805599453))


#################################
#     Tests for _check_mask     #
#################################


def test_check_mask_valid() -> None:
    context = make_context(2, sizes={"time": 3}, rng=1, device="cpu")
    _check_mask(torch.ones(2, 3, dtype=torch.bool), "time", context)


def test_check_mask_not_boolean() -> None:
    context = make_context(2, sizes={"time": 3}, rng=1, device="cpu")
    with pytest.raises(TypeError, match=r"'time_mask' has to be boolean"):
        _check_mask(torch.ones(2, 3), "time", context)


def test_check_mask_of_another_axis() -> None:
    context = make_context(2, sizes={"node": 3}, rng=1, device="cpu")
    _check_mask(torch.ones(2, 3, dtype=torch.bool), "node", context)


def test_check_mask_incorrect_shape() -> None:
    context = make_context(2, sizes={"time": 3}, rng=1, device="cpu")
    with pytest.raises(ValueError, match=r"has to have the shape"):
        _check_mask(torch.ones(3, 2, dtype=torch.bool), "time", context)


def test_model_variable_names() -> None:
    model = Model({"x": Normal(), "y": "x"}, outputs=["y"]).update(z=Normal())
    assert model.variable_names == ("x", "y", "z")


###############################
#     Tests for mask_name     #
###############################


def test_mask_name() -> None:
    assert mask_name("node") == "node_mask"


#################################
#     Tests for split_sizes     #
#################################


def test_split_sizes() -> None:
    assert split_sizes({"time": (2, 5), "node": 3}, ["time", "node"], ["x"]) == (
        {"time": 5, "node": 3},
        {"time": 2},
    )


def test_split_sizes_none() -> None:
    assert split_sizes(None, [], ["x"]) == ({}, {})


@pytest.mark.parametrize("size", [1.5, (1, 1.5), (1.5, 2)])
def test_split_sizes_incorrect_type(size: object) -> None:
    with pytest.raises(TypeError, match=r"sizes\['time'\]"):
        split_sizes({"time": size}, ["time"], ["x"])


@pytest.mark.parametrize("size", [-1, (-1, 5), (6, 5), (1, 2, 3)])
def test_split_sizes_incorrect_value(size: object) -> None:
    with pytest.raises(ValueError, match=r"sizes\['time'\]"):
        split_sizes({"time": size}, ["time"], ["x"])


def test_split_sizes_incorrect_mapping() -> None:
    with pytest.raises(TypeError, match=r"sizes"):
        split_sizes([("time", 2)], ["time"], ["x"])


def test_split_sizes_mask_variable() -> None:
    with pytest.raises(ValueError, match=r"already a variable"):
        split_sizes({"time": (1, 5)}, ["time"], ["x", "time_mask"])


#####################################
#     Tests for shared objects     #
#####################################


def test_model_shared_object_is_one_value() -> None:
    u = Uniform()
    batch = Model({"y": u + 1, "x": u}).sample(3, rng=1)
    assert torch.equal(batch["y"], batch["x"] + 1)


def test_model_shared_object_with_the_values_of_the_variable() -> None:
    u = Uniform()
    batch = Model({"x": u, "y": u}).sample(3, rng=1)
    assert torch.equal(batch["x"], Model({"x": Uniform()}).sample(3, rng=1)["x"])


def test_model_variables_of_one_object_have_their_own_tensors() -> None:
    u = Uniform()
    batch = Model({"x": u, "y": u}).sample(3, rng=1)
    assert batch["x"] is not batch["y"]


def test_model_shared_anonymous_object_has_the_stream_of_its_first_use() -> None:
    u = Uniform()
    batch = Model({"x": u * 1, "y": u * 2}).sample(3, rng=1)
    assert torch.equal(batch["x"], Model({"x": Uniform() * 1}).sample(3, rng=1)["x"])


def test_model_update_of_shared_object_reads_the_previous_value() -> None:
    u = Constant(1.0)
    v = Uniform(low=u, high=u)
    assert Model({"x": v}).update(x=v + 1).sample(2)["x"].tolist() == [2.0, 2.0]


def test_model_do_changes_the_users_of_the_object() -> None:
    u = Uniform()
    model = Model({"x": u, "y": u + 1}).do(x=1.0)
    assert model.sample(2)["y"].tolist() == [2.0, 2.0]


def test_model_do_keeps_the_streams_of_the_shared_objects() -> None:
    u = Uniform()
    model = Model({"x": u * 2, "y": u * 3})
    y = model.sample(3, rng=1)["y"]
    assert torch.equal(model.do(x=1.0).sample(3, rng=1)["y"], y)


def test_model_shared_object_configuration() -> None:
    u = Uniform()
    model = Model({"x": u * 2, "y": u * 3}).do(x=1.0)
    loaded = Model.resolve(model.to_config())
    assert objects_are_equal(loaded.sample(3, rng=1), model.sample(3, rng=1))


def test_model_shared_object_log_prob() -> None:
    u = Normal()
    model = Model({"x": u, "y": Normal(mean=u)})
    assert model.log_prob(model.sample(3, rng=1, keep="all")).shape == (3,)


def test_model_copy_keeps_shared_objects() -> None:
    u = Uniform()
    model = copy.deepcopy(Model({"y": u - u}))
    assert model.sample(2, rng=1)["y"].tolist() == [0.0, 0.0]


##################################
#     Tests for nested models     #
##################################


def make_nested() -> Model:
    user = Model({"age": Uniform(18.0, 80.0)}).update(income=Ref("age") * 2)
    return Model({"user": user, "double": Ref("user/age") * 2})


def test_model_nested_names() -> None:
    assert list(make_nested().sample(2, rng=1)) == ["user/age", "user/income", "double"]


def test_model_nested_values() -> None:
    batch = make_nested().sample(2, rng=1)
    assert torch.equal(batch["double"], batch["user/income"])


def test_model_nested_has_the_values_of_the_stream_of_its_path() -> None:
    batch = Model({"a": Model({"b": Uniform()})}).sample(3, rng=1)
    keys = Keys(Stream(1, ("a", "b")).key(), torch.arange(3))
    assert torch.equal(batch["a/b"], keys.uniform((3,)))


def test_model_nested_outputs() -> None:
    inner = Model({"a": Uniform(), "b": Ref("a")}, outputs=["b"])
    model = Model({"m": inner, "c": 1.0}, outputs=["m"])
    assert list(model.sample(2)) == ["m/b"]


def test_model_nested_keep_all() -> None:
    inner = Model({"a": Uniform(), "b": Ref("a")}, outputs=["b"])
    assert list(Model({"m": inner}).sample(2, keep="all")) == ["m/a", "m/b"]


def test_model_nested_twice() -> None:
    nested = Model({"x": Model({"a": Model({"b": 1.0}), "c": Ref("a/b") + 1})})
    assert nested.sample(1)["x/c"].tolist() == [2.0]


def test_model_nested_two_copies_are_independent() -> None:
    inner = Model({"a": Uniform()}).to_config()
    batch = Model({"x": Model.resolve(inner), "y": Model.resolve(inner)}).sample(3, rng=1)
    assert not torch.equal(batch["x/a"], batch["y/a"])


def test_model_same_random_model_object_twice() -> None:
    inner = Model({"a": Uniform()})
    with pytest.raises(ValueError, match=r"nested model 'x' and in the nested model 'y'"):
        Model({"x": inner, "y": inner})


def test_model_same_deterministic_model_object_twice() -> None:
    inner = Model({"a": Constant(1.0) + 1.0})
    assert Model({"x": inner, "y": inner}).sample(1)["y/a"].tolist() == [2.0]


def test_model_random_object_in_model_and_nested_model() -> None:
    u = Uniform()
    with pytest.raises(ValueError, match=r"in the nested model 'x' and in the model"):
        Model({"x": Model({"a": u}), "b": u + 1.0})


def test_model_random_object_in_and_out_of_a_step() -> None:
    u = Uniform()
    scan = Scan(init={"x": 0.0}, step={"x": prev("x") + u}, output="x")
    with pytest.raises(ValueError, match=r"in the model and in the step of a Scan"):
        Model({"level": u, "series": scan})


def test_model_intervention_with_a_random_object_of_a_nested_model() -> None:
    u = Uniform()
    model = Model({"x": Model({"a": u}), "b": Normal()})
    with pytest.raises(ValueError, match=r"cannot be one value"):
        model.do(b=u)


############################
#     Tests for _place     #
############################


def test_place_model() -> None:
    assert _place("") == "the model"


def test_place_nested_model() -> None:
    assert _place("a/b/") == "the nested model 'a/b'"


def test_model_nested_cannot_read_the_outer_variables() -> None:
    with pytest.raises(ValueError, match=r"not a variable of the model"):
        Model({"a": Ref("b")})


def test_model_nested_do() -> None:
    batch = make_nested().do(**{"user/age": 30.0}).sample(2, rng=1)
    assert batch["double"].tolist() == [60.0, 60.0]


def test_model_nested_do_removes_the_updates_of_the_nested_model() -> None:
    batch = make_nested().do(**{"user/income": 1.0}).sample(2, rng=1)
    assert batch["user/income"].tolist() == [1.0, 1.0]


def test_model_nested_update() -> None:
    model = make_nested().update(**{"user/age": Ref("user/age") * 0})
    assert model.sample(2, rng=1)["double"].tolist() == [0.0, 0.0]


def test_model_nested_configuration() -> None:
    model = make_nested()
    loaded = Model.resolve(json.loads(json.dumps(model.to_config())))
    assert objects_are_equal(loaded.sample(3, rng=1), model.sample(3, rng=1))


def test_model_nested_log_prob() -> None:
    model = Model({"m": Model({"a": Normal()}), "b": Normal(mean="m/a")})
    assert model.log_prob(model.sample(3, rng=1, keep="all")).shape == (3,)


def test_model_name_with_a_separator_of_namespaces() -> None:
    with pytest.raises(ValueError, match=r"cannot contain '/'"):
        Model({"a/b": 1.0})


def test_model_interventions_not_a_mapping() -> None:
    with pytest.raises(TypeError, match=r"interventions"):
        Model({"a": 1.0}, interventions=[1.0])


def test_model_interventions() -> None:
    assert Model({"a": 1.0}, interventions={"a": 2.0}).sample(1)["a"].tolist() == [2.0]


###################################
#     Tests for _as_variable     #
###################################


def test_as_variable_model() -> None:
    model = Model({"a": 1.0})
    assert _as_variable(model) is model


def test_as_variable_configuration_of_a_model() -> None:
    assert isinstance(_as_variable(Model({"a": 1.0}).to_config()), Model)


def test_as_variable_expression() -> None:
    assert isinstance(_as_variable("x"), Ref)


##############################
#     Tests for _expand     #
##############################


def test_expand() -> None:
    assert _expand(["g", "b", "g/a"], {"g": ["g/a", "g/c"]}) == ["g/a", "g/c", "b"]


################################
#     Tests for _flatten     #
################################


def test_flatten() -> None:
    flat = _flatten(Model({"m": Model({"a": 1.0}), "b": 2.0}).do(**{"m/a": 3.0}))
    assert (list(flat.variables), list(flat.interventions), flat.outputs, flat.groups) == (
        ["m/a", "b"],
        ["m/a"],
        ["m/a", "b"],
        {"m": ["m/a"]},
    )


def test_check_name_valid() -> None:
    _check_name("a/b", "@")


def test_check_name_not_a_string() -> None:
    with pytest.raises(TypeError, match=r"name"):
        _check_name(1, "@")


def test_model_log_prob_of_a_variable_computed_from_a_periodic_series() -> None:
    model = Model({"x": Normal(axes="time"), "y": Periodic(Constant(2.0, axes="time"), 2)})
    batch = model.sample(3, sizes={"time": 5}, rng=1, keep="all")
    del batch["y"]
    assert model.log_prob(batch).shape == (3,)


######################################
#     Tests for mixture densities    #
######################################


def normal(value: torch.Tensor, mean: float) -> torch.Tensor:
    return torch.distributions.Normal(mean, 1.0).log_prob(value)


def two_normals(**kwargs: object) -> Mixture:
    return Mixture([Normal(-1.0), Normal(2.0)], **kwargs)


def test_log_prob_mixture() -> None:
    x = torch.tensor([-1.0, 0.5, 3.0])
    out = Model({"x": two_normals(weights=[1.0, 3.0])}).log_prob({"x": x})
    expected = (0.25 * normal(x, -1.0).exp() + 0.75 * normal(x, 2.0).exp()).log()
    assert objects_are_allclose(out, expected)


def test_log_prob_mixture_event_dimensions() -> None:
    mixture = Mixture([Normal(-1.0, shape=(2,)), Normal(2.0, shape=(2,))])
    x = torch.tensor([[0.0, 1.0]])
    expected = (
        0.5 * normal(x, -1.0).sum(dim=1).exp() + 0.5 * normal(x, 2.0).sum(dim=1).exp()
    ).log()
    assert objects_are_allclose(Model({"x": mixture}).log_prob({"x": x}), expected)


def test_log_prob_mixture_given_index() -> None:
    model = Model({"z": Categorical([1.0, 1.0]), "x": two_normals(index="z")})
    x, z = torch.tensor([0.5]), torch.tensor([1])
    expected = normal(x, 2.0) + math.log(0.5)
    assert objects_are_allclose(model.log_prob({"x": x, "z": z}), expected)


def test_log_prob_mixture_constant_index() -> None:
    x = torch.tensor([0.5])
    out = Model({"x": two_normals(index=0)}).log_prob({"x": x})
    assert objects_are_allclose(out, normal(x, -1.0))


def test_log_prob_mixture_time_steps_share_the_component() -> None:
    mixture = Mixture([Normal(-1.0, axes="time"), Normal(2.0, axes="time")])
    x = torch.tensor([[0.0, 1.0]])
    expected = (
        0.5 * normal(x, -1.0).sum(dim=1).exp() + 0.5 * normal(x, 2.0).sum(dim=1).exp()
    ).log()
    assert objects_are_allclose(Model({"x": mixture}).log_prob({"x": x}), expected)


def test_log_prob_mixture_padding() -> None:
    mixture = Mixture([Normal(-1.0, axes="time"), Normal(2.0, axes="time")])
    x = torch.tensor([[0.0, 100.0]])
    mask = torch.tensor([[True, False]])
    expected = (0.5 * normal(x[:, 0], -1.0).exp() + 0.5 * normal(x[:, 0], 2.0).exp()).log()
    out = Model({"x": mixture}).log_prob({"x": x, "time_mask": mask})
    assert objects_are_allclose(out, expected)


def test_log_prob_mixture_of_mixtures() -> None:
    model = Model({"x": Mixture([two_normals(), Normal(5.0)])})
    x = torch.tensor([0.5])
    inner = 0.5 * normal(x, -1.0).exp() + 0.5 * normal(x, 2.0).exp()
    expected = (0.5 * inner + 0.5 * normal(x, 5.0).exp()).log()
    assert objects_are_allclose(model.log_prob({"x": x}), expected)


def test_log_prob_mixture_integrates_to_one() -> None:
    grid = torch.linspace(-12.0, 13.0, 5001)
    density = Model({"x": two_normals()}).log_prob({"x": grid}).exp()
    assert torch.trapezoid(density, grid).item() == pytest.approx(1.0, abs=1e-4)


def test_log_prob_mixture_constant_component() -> None:
    model = Model({"x": Mixture([Normal(), 1.0])})
    with pytest.raises(NotImplementedError, match=r"not a law"):
        model.log_prob({"x": torch.zeros(1)})


def test_log_prob_mixture_component_is_a_variable() -> None:
    model = Model({"a": Normal(), "x": Mixture(["a", Normal()])})
    with pytest.raises(NotImplementedError, match=r"used elsewhere"):
        model.log_prob({"x": torch.zeros(1), "a": torch.zeros(1)})


def test_log_prob_mixture_shared_component() -> None:
    component = Normal()
    model = Model({"x": Mixture([component, Normal()]), "y": Mixture([component, Normal()])})
    with pytest.raises(NotImplementedError, match=r"used elsewhere"):
        model.log_prob({"x": torch.zeros(1), "y": torch.zeros(1)})


def test_log_prob_mixture_component_without_time() -> None:
    model = Model({"x": Mixture([Normal(axes="time"), Normal()])})
    with pytest.raises(NotImplementedError, match=r"does not have its axes"):
        model.log_prob({"x": torch.zeros(1, 2)})


def test_log_prob_mixture_index_out_of_range() -> None:
    model = Model({"z": Categorical([1.0, 1.0, 1.0]), "x": two_normals(index=Ref("z") * 1)})
    with pytest.raises(ValueError, match=r"has to be in \[0, 2\)"):
        model.log_prob({"x": torch.zeros(1), "z": torch.tensor([2])})


@pytest.mark.parametrize(
    ("expr", "expected"), [(Normal(), True), (two_normals(), True), (Constant(1.0), False)]
)
def test_has_density(expr: Expr, expected: bool) -> None:
    assert _has_density(expr) is expected


def test_log_prob_mixture_choice_of_each_step() -> None:
    x = torch.tensor([[0.0, 1.0]])
    expected = (0.5 * normal(x, -1.0).exp() + 0.5 * normal(x, 2.0).exp()).log().sum(dim=1)
    mixture = Mixture(
        [Normal(-1.0, axes="time"), Normal(2.0, axes="time")],
        index=Categorical([1.0, 1.0], axes="time"),
    )
    assert objects_are_allclose(Model({"x": mixture}).log_prob({"x": x}), expected)


def test_log_prob_mixture_given_index_of_each_step() -> None:
    mixture = Mixture([Normal(-1.0, axes="time"), Normal(2.0, axes="time")], index="z")
    model = Model({"z": Categorical([1.0, 1.0], axes="time"), "x": mixture})
    x, z = torch.tensor([[0.0, 1.0]]), torch.tensor([[0, 1]])
    expected = normal(x[:, 0], -1.0) + normal(x[:, 1], 2.0) + 2 * math.log(0.5)
    assert objects_are_allclose(model.log_prob({"x": x, "z": z}), expected)


def nested_series(index: object) -> Mixture:
    inner = [
        Mixture([Normal(axes="time"), Normal(1.0, axes="time")]),
        Mixture([Normal(axes="time"), Normal(1.0, axes="time")]),
    ]
    return Mixture(inner, index=index)


@pytest.mark.parametrize(
    "index",
    [Categorical([1.0, 1.0], axes="time"), Constant(0, axes="time")],
    ids=["law", "constant"],
)
def test_log_prob_mixture_components_not_independent_in_time(index: Expr) -> None:
    model = Model({"x": nested_series(index)})
    with pytest.raises(NotImplementedError, match=r"not independent along its axes"):
        model.log_prob({"x": torch.zeros(1, 2)})


def test_log_prob_mixture_one_given_choice_for_all_steps() -> None:
    mixture = Mixture([Normal(-1.0, axes="time"), Normal(2.0, axes="time")], index=1)
    x = torch.tensor([[0.0, 1.0]])
    out = Model({"x": mixture}).log_prob({"x": x})
    assert objects_are_allclose(out, normal(x, 2.0).sum(dim=1))


##################################
#     Tests for _apply_masks     #
##################################


def test_apply_masks_no_mask() -> None:
    value = torch.ones(2, 3)
    assert _apply_masks(value, ("time",), {}) is value


def test_apply_masks_repeated_axis() -> None:
    masks = {"node": torch.tensor([[True, False]])}
    out = _apply_masks(torch.ones(1, 2, 2), ("node", "node"), masks)
    assert out.tolist() == [[[1.0, 0.0], [0.0, 0.0]]]


def test_apply_masks_does_not_modify_the_value() -> None:
    value = torch.ones(1, 2)
    _apply_masks(value, ("time",), {"time": torch.tensor([[True, False]])})
    assert value.tolist() == [[1.0, 1.0]]


################################
#     Tests for named axes     #
################################


def make_panel() -> Model:
    return Model(
        {
            "series": Normal(axes="series"),
            "time": Normal(axes="time"),
            "value": Ref("series") + Ref("time"),
        }
    )


def test_model_axes_in_order_of_appearance() -> None:
    assert make_panel().axes == ("series", "time")


def test_sample_values_align_by_name() -> None:
    batch = make_panel().sample(2, sizes={"series": 3, "time": 4}, rng=1)
    assert torch.equal(batch["value"], batch["series"][:, :, None] + batch["time"][:, None, :])


def test_sample_variable_axis_mask() -> None:
    batch = make_panel().sample(50, sizes={"series": (1, 3), "time": 4}, rng=1)
    assert not batch["value"][~batch["series_mask"]].any()


def test_sample_two_masks() -> None:
    batch = make_panel().sample(2, sizes={"series": (1, 3), "time": (1, 4)}, rng=1)
    assert sorted(batch) == ["series", "series_mask", "time", "time_mask", "value"]


@pytest.mark.parametrize("axis", ["first", "second"])
def test_law_on_two_axes_longer_axis_keeps_the_start(axis: str) -> None:
    law = Normal(axes=("first", "second"), shape=(2,))
    sizes = {"first": 3, "second": 3}
    short = law.sample(2, sizes=sizes, rng=1)
    longer = law.sample(2, sizes={**sizes, axis: 5}, rng=1)
    assert torch.equal(longer[:, :3, :3], short)


def test_law_on_two_axes_index_gives_the_slice() -> None:
    law = Uniform(axes=("node", "time"))
    sizes = {"node": 3, "time": 4}
    assert torch.equal(
        law.sample(index=[2, 3], sizes=sizes, rng=1), law.sample(4, sizes=sizes, rng=1)[2:]
    )


def test_law_on_two_axes_values_differ() -> None:
    value = Uniform(axes=("node", "time")).sample(2, sizes={"node": 3, "time": 4}, rng=1)
    assert value.unique().numel() == 24


def test_law_on_a_repeated_axis() -> None:
    law = Uniform(axes=("node", "node"))
    assert law.sample(2, sizes={"node": 3}, rng=1).shape == (2, 3, 3)


def test_operation_over_an_axis_that_is_not_the_first() -> None:
    model = Model({"x": Normal(axes=("node", "time")), "y": Cumsum()("x")})
    batch = model.sample(2, sizes={"node": 3, "time": 4}, rng=1)
    assert torch.equal(batch["y"], batch["x"].cumsum(dim=2))


def test_operation_over_another_axis() -> None:
    model = Model({"x": Normal(axes=("node", "time")), "y": Cumsum(axis="node")("x")})
    batch = model.sample(2, sizes={"node": 3, "time": 4}, rng=1)
    assert torch.equal(batch["y"], batch["x"].cumsum(dim=1))


def test_operation_over_an_axis_with_its_mask() -> None:
    model = Model({"x": Normal(axes=("node", "time")), "y": Sort()("x")})
    batch = model.sample(20, sizes={"node": 2, "time": (1, 4)}, rng=1)
    assert torch.equal(batch["y"] == 0, batch["x"] == 0)


def test_recurrence_over_time_for_each_node() -> None:
    walk = Scan(init={"x": 0.0}, step={"x": prev("x") + Ref("drift")}, output="x")
    model = Model({"drift": Uniform(axes="node"), "y": walk})
    batch = model.sample(2, sizes={"node": 3, "time": 4}, rng=1)
    expected = batch["drift"][:, :, None] * torch.arange(1, 5)
    assert torch.allclose(batch["y"], expected)


def test_log_prob_two_axes() -> None:
    model = Model({"x": Uniform(0.0, 2.0, axes=("node", "time"))})
    log_prob = model.log_prob({"x": torch.ones(1, 2, 3)})
    # 6 values of density 1/2
    assert log_prob.tolist() == pytest.approx([-4.1588830833596715])


def test_log_prob_two_axes_ignores_padded_steps() -> None:
    model = Model({"x": Uniform(0.0, 2.0, axes=("node", "time"))})
    values = {"x": torch.ones(1, 2, 3), "node_mask": torch.tensor([[True, False]])}
    assert model.log_prob(values).tolist() == pytest.approx([-2.0794415416798357])


def test_log_prob_mixture_with_one_choice_for_each_node() -> None:
    components = [
        Uniform(0.0, 1.0, axes=("node", "time")),
        Uniform(0.0, 2.0, axes=("node", "time")),
    ]
    model = Model({"x": Mixture(components, index=Categorical([1.0, 1.0], axes="node"))})
    log_prob = model.log_prob({"x": torch.full((1, 1, 2), 0.5)})
    # log(0.5 * 1 + 0.5 * 0.25)
    assert log_prob.tolist() == pytest.approx([-0.4700036292457356])


###########################################
#     Tests for transformed densities     #
###########################################


def standard(value: torch.Tensor, loc: float = 0.0, scale: float = 1.0) -> torch.Tensor:
    return torch.distributions.Normal(loc, scale).log_prob(value)


@pytest.mark.parametrize(
    ("expr", "loc", "scale"),
    [
        (Normal() + 2.0, 2.0, 1.0),
        (2.0 + Normal(), 2.0, 1.0),
        (Normal() - 2.0, -2.0, 1.0),
        (2.0 - Normal(), 2.0, 1.0),
        (-Normal(), 0.0, 1.0),
        (3.0 * Normal(), 0.0, 3.0),
        (Normal() * -3.0, 0.0, 3.0),
        (Normal() / 4.0, 0.0, 0.25),
        (1.0 + 2.0 * Normal(), 1.0, 2.0),
    ],
    ids=["add", "radd", "sub", "rsub", "neg", "mul", "negative-mul", "div", "affine"],
)
def test_log_prob_transformed_law(expr: Expr, loc: float, scale: float) -> None:
    value = torch.tensor([-1.0, 0.5, 2.0])
    assert objects_are_allclose(
        Model({"x": expr}).log_prob({"x": value}), standard(value, loc, scale)
    )


def test_log_prob_exp_of_law() -> None:
    model = Model({"x": Exp()(Normal())})
    value = torch.tensor([0.5, 2.0])
    assert objects_are_allclose(model.log_prob({"x": value}), standard(value.log()) - value.log())


def test_log_prob_exp_outside_the_support() -> None:
    model = Model({"x": Exp()(Normal())})
    assert model.log_prob({"x": torch.tensor([-1.0, 0.0])}).tolist() == [-torch.inf, -torch.inf]


def test_log_prob_log_of_law() -> None:
    model = Model({"x": Log()(Uniform(1.0, 2.0))})
    value = torch.tensor([0.5])
    assert objects_are_allclose(model.log_prob({"x": value}), value)


def test_log_prob_transformation_of_a_variable() -> None:
    model = Model({"mean": Normal(), "y": Ref("mean") + Normal()})
    values = {"mean": torch.tensor([1.0]), "y": torch.tensor([3.0])}
    expected = standard(values["mean"]) + standard(values["y"], 1.0)
    assert objects_are_allclose(model.log_prob(values), expected)


def test_log_prob_transformation_sums_the_event_dimensions() -> None:
    model = Model({"x": 2.0 * Normal(shape=(3,))})
    assert objects_are_allclose(
        model.log_prob({"x": torch.zeros(2, 3)}), 3 * standard(torch.zeros(2), 0.0, 2.0)
    )


def test_log_prob_transformation_over_time_ignores_padded_steps() -> None:
    model = Model({"x": 2.0 * Normal(axes="time")})
    values = {"x": torch.zeros(1, 3), "time_mask": torch.tensor([[True, False, False]])}
    assert objects_are_allclose(model.log_prob(values), standard(torch.zeros(1), 0.0, 2.0))


def test_log_prob_transformation_of_a_mixture() -> None:
    model = Model({"x": 2.0 * Mixture([Normal(), Normal()])})
    value = torch.tensor([1.0])
    assert objects_are_allclose(model.log_prob({"x": value}), standard(value, 0.0, 2.0))


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        (Normal() + Normal(), r"has 2 random inputs"),
        (Normal() * 0.0, r"Mul cannot be inverted"),
        (Normal() / Constant(0.0), r"Div cannot be inverted"),
        (2.0 / (1.0 + Uniform()), r"Div cannot be inverted"),
        (Normal() + torch.zeros(3), r"changes the shape or the kind"),
    ],
    ids=["two-random", "zero-mul", "zero-div", "denominator", "broadcast"],
)
def test_log_prob_transformation_without_density(expr: Expr, message: str) -> None:
    model = Model({"x": expr})
    value = model.sample(2, rng=1)["x"]
    with pytest.raises(NotImplementedError, match=message):
        model.log_prob({"x": value})


def test_log_prob_transformation_used_elsewhere() -> None:
    noise = Normal()
    model = Model({"x": noise + 1.0, "y": noise + 2.0})
    with pytest.raises(NotImplementedError, match=r"is used elsewhere"):
        model.log_prob({"x": torch.zeros(1), "y": torch.zeros(1)})


def test_needs_draw() -> None:
    model = Model({"x": Normal() + 1.0})
    assert model._needs_draw(model._current["x"], {})


def test_needs_draw_known_input() -> None:
    model = Model({"x": Normal(), "y": Ref("x") + 1.0})
    assert not model._needs_draw(model._current["y"], {model._current["x"]: torch.zeros(1)})


def test_needs_draw_deterministic() -> None:
    model = Model({"x": Constant(1.0) + 1.0})
    assert not model._needs_draw(model._current["x"], {})


def test_needs_draw_signal_without_noise() -> None:
    model = Model({"x": Arange() + 1})
    assert not model._needs_draw(model._current["x"], {})


def test_schema_random() -> None:
    model = Model({"x": Normal(), "y": Ref("x") + 1.0, "z": 2.0})
    assert [var.random for var in model.schema.values()] == [True, True, False]


@pytest.mark.parametrize(("expr", "expected"), [(2.0 * Normal(), True), (abs(Normal()), False)])
def test_has_density_operation(expr: Expr, expected: bool) -> None:
    assert _has_density(expr) is expected


###############################
#     Tests for posterior     #
###############################


def label_model() -> Model:
    return Model({"y": Categorical(torch.ones(2)), "x": 2.0 * Cast("float")("y") + Normal()})


def test_posterior() -> None:
    # the log ratio of the densities of 0.0 under the means 0 and 2 is 2
    assert objects_are_allclose(
        label_model().posterior("y", {"x": torch.tensor([1.0, 0.0])}),
        torch.tensor([[0.5, 0.5], [0.8807970779778825, 0.11920292202211755]]),
    )


def test_posterior_ignores_the_value_of_the_target() -> None:
    values = {"x": torch.tensor([1.0]), "y": torch.tensor([1])}
    assert objects_are_allclose(label_model().posterior("y", values), torch.tensor([[0.5, 0.5]]))


def test_posterior_uses_the_prior() -> None:
    model = Model({"y": Categorical(torch.tensor([1.0, 3.0])), "x": Normal()})
    assert objects_are_allclose(
        model.posterior("y", {"x": torch.zeros(1)}), torch.tensor([[0.25, 0.75]])
    )


def test_posterior_marginal_of_each_component() -> None:
    model = Model({"y": Bernoulli(0.25, shape=(2,)), "x": Normal()})
    assert objects_are_allclose(
        model.posterior("y", {"x": torch.zeros(1)}),
        torch.tensor([[[0.75, 0.25], [0.75, 0.25]]]),
    )


def test_posterior_does_not_change_the_values() -> None:
    values = {"x": torch.tensor([1.0])}
    label_model().posterior("y", values)
    assert objects_are_equal(values, {"x": torch.tensor([1.0])})


def test_posterior_deterministic_observation() -> None:
    model = Model({"y": Categorical(torch.ones(3)), "x": Ref("y") * 2})
    assert objects_are_equal(
        model.posterior("y", {"x": torch.tensor([4])}), torch.tensor([[0.0, 0.0, 1.0]])
    )


def test_posterior_impossible_values() -> None:
    model = Model({"y": Categorical(torch.ones(3)), "x": Ref("y") * 2})
    with pytest.raises(ValueError, match=r"impossible for every category"):
        model.posterior("y", {"x": torch.tensor([3])})


def test_posterior_ignores_variables_that_are_not_needed() -> None:
    model = Model({"y": Categorical(torch.ones(2)), "x": Normal(), "z": Normal(mean="x")})
    assert objects_are_allclose(
        model.posterior("y", {"x": torch.zeros(1)}), torch.tensor([[0.5, 0.5]])
    )


def test_posterior_missing_latent_variable() -> None:
    model = Model({"y": Categorical(torch.ones(2)), "z": Normal(), "x": Normal(mean="z")})
    with pytest.raises(ValueError, match=r"cannot compute 'z'"):
        model.posterior("y", {"x": torch.zeros(1)})


@pytest.mark.parametrize(
    ("variables", "message"),
    [
        ({"y": Normal()}, r"has to have categories"),
        ({"y": Categorical(torch.ones(2), axes="time")}, r"has to have categories and no axes"),
        ({"y": Bernoulli(shape=(13,))}, r"too many values"),
    ],
    ids=["float", "axes", "large"],
)
def test_posterior_incorrect_target(variables: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Model(variables).posterior("y", {"y": torch.zeros(1)})


def test_posterior_unknown_target() -> None:
    with pytest.raises(ValueError, match=r"Unknown variables"):
        label_model().posterior("z", {"x": torch.zeros(1)})


def test_posterior_values_not_mapping() -> None:
    with pytest.raises(TypeError, match=r"values"):
        label_model().posterior("y", 1.0)


###############################
#     Tests for condition     #
###############################


def pair_model() -> Model:
    return Model({"x": Normal(), "y": Normal(mean="x")})


def test_condition_mean_of_the_posterior() -> None:
    particles = pair_model().condition({"y": 2.0}, num_particles=10000, rng=1)
    assert (particles.weights * particles.values["x"]).sum().item() == pytest.approx(1.0, abs=0.05)


def test_condition_weights() -> None:
    particles = pair_model().condition({"y": 2.0}, num_particles=5, rng=1)
    assert objects_are_allclose(
        particles.weights, torch.softmax(standard(torch.full((5,), 2.0) - particles.values["x"]), 0)
    )


def test_condition_observed_values_are_repeated() -> None:
    particles = pair_model().condition({"y": 2.0}, num_particles=3, rng=1)
    assert particles.values["y"].tolist() == [2.0, 2.0, 2.0]


def test_condition_effective_sample_size_of_a_root() -> None:
    particles = pair_model().condition({"x": 1.0}, num_particles=8, rng=1)
    assert particles.effective_sample_size == pytest.approx(8.0)


def test_condition_keeps_the_other_noise() -> None:
    model = pair_model()
    particles = model.condition({"y": 2.0}, num_particles=3, rng=1)
    assert objects_are_equal(particles.values["x"], model.sample(3, rng=1, keep="all")["x"])


def test_condition_children_read_the_observed_value() -> None:
    model = Model({"x": Normal(), "z": Ref("x") * 2.0})
    assert model.condition({"x": 3.0}, num_particles=2, rng=1).values["z"].tolist() == [6.0, 6.0]


def test_condition_transformed_law() -> None:
    model = Model({"x": Normal(), "y": Ref("x") + Normal()})
    particles = model.condition({"y": 2.0}, num_particles=10000, rng=1)
    assert (particles.weights * particles.values["x"]).sum().item() == pytest.approx(1.0, abs=0.05)


def test_condition_axis() -> None:
    model = Model({"x": Normal(axes="time")})
    particles = model.condition({"x": [1.0, 2.0, 3.0]}, num_particles=2, rng=1)
    assert particles.values["x"].tolist() == [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]


@pytest.mark.parametrize(
    ("variables", "observed", "error", "message"),
    [
        ({"x": Normal()}, {}, ValueError, r"observed"),
        ({"x": Normal()}, {"z": 1.0}, ValueError, r"Unknown variables"),
        ({"x": abs(Normal())}, {"x": 1.0}, NotImplementedError, r"not a law"),
        ({"x": Normal(), "y": Ref("x")}, {"y": 1.0}, NotImplementedError, r"not a law"),
        ({"x": Normal(), "y": Ref("x") * 2.0}, {"y": 1.0}, ValueError, r"it is deterministic"),
        ({"x": Normal(shape=(2,))}, {"x": [1.0, 2.0, 3.0]}, ValueError, r"does not fit"),
        ({"x": Uniform()}, {"x": 2.0}, ValueError, r"impossible for all the particles"),
    ],
    ids=["empty", "unknown", "no-density", "alias", "deterministic", "shape", "impossible"],
)
def test_condition_incorrect(
    variables: dict, observed: dict, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        Model(variables).condition(observed, num_particles=4, rng=1)


def test_condition_incorrect_num_particles() -> None:
    with pytest.raises(ValueError, match=r"num_particles"):
        pair_model().condition({"y": 1.0}, num_particles=0)


def test_condition_range_of_sizes() -> None:
    model = Model({"x": Normal(axes="time")})
    with pytest.raises(ValueError, match=r"cannot be ranges"):
        model.condition({"x": 1.0}, sizes={"time": (1, 2)})


def test_particles() -> None:
    particles = Particles({}, torch.ones(1), 1.0)
    assert (particles.values, particles.effective_sample_size) == ({}, 1.0)


def test_read_observed() -> None:
    model = pair_model()
    context, given = model._read_observed(
        {"y": 2.0}, num_particles=2, sizes=None, rng=1, device=None
    )
    assert context.num_examples == 2
    assert objects_are_equal(given, {model._current["y"]: torch.tensor([2.0, 2.0])})


def test_read_values() -> None:
    mask = torch.tensor([[True, False]])
    given, context = Model({"x": Normal(axes="time")})._read_values(
        {"x": torch.zeros(1, 2), "time_mask": mask}
    )
    assert list(given) == ["x"]
    assert objects_are_equal(context.masks, {"time": mask})


def test_log_joint_verify() -> None:
    model = Model({"x": Normal(), "y": Ref("x") * 2.0})
    given, context = model._read_values({"x": torch.zeros(2), "y": torch.tensor([0.0, 1.0])})
    assert model._log_joint(given, context, verify=True)[1].item() == -torch.inf


def test_find_ancestors() -> None:
    model = Model({"x": Normal(), "y": Normal(mean="x"), "z": Normal()})
    ancestors = model._find_ancestors(["y"])
    assert (model._current["x"] in ancestors, model._current["z"] in ancestors) == (True, False)


def test_split_values() -> None:
    model = Model(
        {"a": Normal(shape=(2,)), "b": Integer(0, 3, shape=(1,)), "c": Concat()("a", "b")}
    )
    values = model._split_values({"c": torch.tensor([[1.0, 2.0, 1.0]])})
    assert objects_are_equal(
        values,
        {
            "c": torch.tensor([[1.0, 2.0, 1.0]]),
            "a": torch.tensor([[1.0, 2.0]]),
            "b": torch.tensor([[1]]),
        },
    )


def test_split_values_keeps_given_values() -> None:
    model = Model({"a": Normal(shape=(1,)), "c": Concat()("a", "a")})
    values = model._split_values({"a": torch.zeros(1, 1), "c": torch.ones(1, 2)})
    assert values["a"].tolist() == [[0.0]]


def test_split_values_unnamed_input() -> None:
    model = Model({"c": Concat()(Normal(shape=(1,)), Normal(shape=(1,)))})
    assert list(model._split_values({"c": torch.ones(1, 2)})) == ["c"]


@pytest.mark.parametrize(
    ("value", "kind", "expected"),
    [
        (torch.tensor([1.0]), "int", torch.tensor([1])),
        (torch.tensor([1]), "float", torch.tensor([1.0])),
        (torch.tensor([1.0]), "bool", torch.tensor([True])),
        (
            torch.tensor([1.0], dtype=torch.float64),
            "float",
            torch.tensor([1.0], dtype=torch.float64),
        ),
    ],
)
def test_as_kind(value: torch.Tensor, kind: str, expected: torch.Tensor) -> None:
    assert objects_are_equal(_as_kind(value, kind), expected)


def test_differs() -> None:
    context = make_context(2, rng=0, device="cpu")
    computed = torch.tensor([[1.0, 2.0], [1.0, 2.0]])
    value = torch.tensor([[1.0, 2.0], [1.0, 3.0]])
    assert _differs(computed, value, (), context).tolist() == [False, True]


def test_differs_ignores_padded_steps() -> None:
    mask = torch.tensor([[True, False]])
    context = replace(make_context(1, sizes={"time": 2}, rng=0, device="cpu"), masks={"time": mask})
    assert _differs(
        torch.tensor([[1, 2]]), torch.tensor([[1, 3]]), ("time",), context
    ).tolist() == [False]


##################################################
#     Tests for the private methods of Model     #
##################################################


def query_context(**sizes: int) -> Context:
    return make_context(2, sizes=sizes, rng=0, device="cpu")


def walk() -> Scan:
    return Scan({"x": 0.0}, {"x": prev("x") + Normal()}, output="x")


def test_names_include_nested_models() -> None:
    model = Model({"user": Model({"age": Normal()}), "z": Normal()})
    assert sorted(model._names) == ["user", "user/age", "z"]


def test_check_names_known() -> None:
    assert Model({"x": Normal()})._check_names(["x"]) is None


def test_check_names_unknown() -> None:
    with pytest.raises(ValueError, match=r"Unknown variables: \['b'\]"):
        Model({"x": Normal()})._check_names(["x", "b"])


def test_evaluate_computes_the_inputs() -> None:
    model = Model({"x": 2.0, "y": Ref("x") * 3.0})
    known = {}
    model._evaluate(model._current["y"], known, query_context())
    assert known[model._current["y"]].tolist() == [6.0, 6.0]


def test_evaluate_keeps_a_known_value() -> None:
    model = Model({"x": Normal()})
    value = torch.tensor([1.0, 2.0])
    index = model._current["x"]
    assert model._evaluate(index, {index: value}, query_context()) is value


def test_compute_deterministic() -> None:
    model = Model({"y": Constant(1.5) * 2.0})
    value = model._compute_deterministic("y", model._current["y"], {}, query_context())
    assert value.tolist() == [3.0, 3.0]


def test_compute_deterministic_missing_law() -> None:
    model = Model({"x": Normal()})
    with pytest.raises(ValueError, match=r"cannot compute 'x': give its value"):
        model._compute_deterministic("x", model._current["x"], {}, query_context())


def test_compute_deterministic_random_without_density() -> None:
    model = Model({"x": walk()})
    with pytest.raises(NotImplementedError, match=r"'x' has no density: it is random"):
        model._compute_deterministic("x", model._current["x"], {}, query_context(time=3))


def test_log_density_law() -> None:
    model = Model({"x": Normal()})
    density = model._log_density(
        "x", model._current["x"], value=torch.zeros(2), known={}, context=query_context()
    )
    assert objects_are_allclose(density, torch.tensor([-0.9189385, -0.9189385]))


def test_log_density_not_a_law() -> None:
    model = Model({"x": walk()})
    with pytest.raises(NotImplementedError, match=r"a part of it is not a law"):
        model._log_density(
            "x",
            model._current["x"],
            value=torch.zeros(2, 3),
            known={},
            context=query_context(time=3),
        )


def test_transformed_density() -> None:
    model = Model({"y": Normal() * 2.0})
    index = model._current["y"]
    expr = model._plan.nodes[index].expr
    density = model._transformed_density(
        "y", expr.op, index, value=torch.zeros(2), known={}, context=query_context()
    )
    # log N(0; 0, 1) - log(2)
    assert objects_are_allclose(density, torch.tensor([-1.6120857, -1.6120857]))


def test_transformed_density_two_random_inputs() -> None:
    model = Model({"y": Normal() + Normal()})
    index = model._current["y"]
    expr = model._plan.nodes[index].expr
    with pytest.raises(NotImplementedError, match=r"an operation has 2 random inputs"):
        model._transformed_density(
            "y", expr.op, index, value=torch.zeros(2), known={}, context=query_context()
        )


def test_selection_density_given_selector() -> None:
    model = Model({"k": Integer(0, 2), "x": Mixture([Normal(0.0), Normal(2.0)], index="k")})
    index = model._current["x"]
    density = model._selection_density(
        "x",
        index,
        model._plan.nodes[index].expr.selection,
        value=torch.zeros(2),
        known={model._current["k"]: torch.tensor([0, 1])},
        context=query_context(),
    )
    assert objects_are_allclose(density, torch.tensor([-0.9189385, -2.9189386]))


def test_selection_density_incorrect_selector() -> None:
    model = Model({"k": Integer(0, 2), "x": Mixture([Normal(0.0), Normal(2.0)], index="k")})
    index = model._current["x"]
    with pytest.raises(ValueError, match=r"The selector of 'x' has to be in \[0, 2\)"):
        model._selection_density(
            "x",
            index,
            model._plan.nodes[index].expr.selection,
            value=torch.zeros(2),
            known={model._current["k"]: torch.tensor([0, 2])},
            context=query_context(),
        )


def test_summed_density() -> None:
    model = Model({"x": Mixture([Normal(0.0), Normal(2.0)], weights=[1.0, 3.0])})
    node = model._plan.nodes[model._current["x"]]
    selector, _ = node.expr.selection
    density = model._summed_density(
        "x",
        node.inputs[selector],
        densities=torch.tensor([[1.0, 2.0], [1.0, 2.0]]).log(),
        axes=(),
        known={},
        context=query_context(),
    )
    # the two components have the same densities, so the weights sum to 1
    assert objects_are_allclose(density, torch.tensor([0.0, 0.6931472]), atol=1e-6)


def test_check_summed_out_anonymous_node() -> None:
    model = Model({"y": Normal() * 2.0})
    child = next(iter(model._plan.nodes[model._current["y"]].inputs.values()))
    assert model._check_summed_out("y", child) is None


def test_check_summed_out_variable() -> None:
    model = Model({"x": Normal(), "y": Ref("x") * 2.0})
    with pytest.raises(NotImplementedError, match=r"a part of it is used elsewhere"):
        model._check_summed_out("y", model._current["x"])


################################################
#     Tests for the compilation of a model     #
################################################


def test_read_versions_update() -> None:
    flat = _flatten(Model({"x": Normal()}).update(x=Ref("x") * 2.0))
    current, nodes = _read_versions(flat, dict(flat.variables), {})
    assert (current, {key: reads for key, (_, reads) in nodes.items()}) == (
        {"x": "x@1"},
        {"x@1": {"x": "x"}, "x": {}},
    )


def test_read_versions_unknown_name() -> None:
    flat = _flatten(Model({"x": Normal()}))
    flat.variables["y"] = flat.variables["x"]._replace(expr=Ref("z"))
    with pytest.raises(ValueError, match=r"'y' reads 'z', which is not a variable"):
        _read_versions(flat, dict(flat.variables), {})


def test_compile() -> None:
    graph = _compile(_flatten(Model({"y": Ref("x") * 2.0, "x": Normal()})))
    assert (graph.order, sorted(graph.current), graph.defined) == (
        ["x", "y"],
        ["x", "y"],
        {"x": True, "y": True},
    )


def test_compile_alias_of_a_variable() -> None:
    graph = _compile(_flatten(Model({"x": Normal(), "y": Ref("x")})))
    assert (graph.current["y"] == graph.current["x"], graph.defined["y"]) == (True, False)


def test_compile_cycle() -> None:
    flat = _flatten(Model({"x": Normal()}))
    flat.variables["x"] = flat.variables["x"]._replace(expr=Ref("x") * 2.0)
    with pytest.raises(ValueError, match=r"cycle"):
        _compile(flat)


def test_assign_model_paths_nested_names() -> None:
    law = Normal()
    flat = _flatten(Model({"user": Model({"age": law})}))
    nodes = {key: (item, {}) for key, item in flat.variables.items()}
    paths = _assign_model_paths(flat, ["user/age"], nodes)
    assert paths["user/"][id(law)].names() == ("user", "age")

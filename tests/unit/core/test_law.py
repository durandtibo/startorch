from __future__ import annotations

from typing import ClassVar

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from typing_extensions import override

from startorch.core import Law, Model, Ref, RejectionLaw, Stream, Truncation, Var
from startorch.core.expr import Context
from startorch.core.keys import Keys
from startorch.core.law import _broadcast_shapes
from startorch.laws import Categorical, NegativeBinomial, Normal, Poisson, Uniform
from startorch.utils.domain import REAL, Domain
from startorch.utils.standard import NORMAL

CPU = torch.device("cpu")


class Shift(Law):
    r"""Add the noise to a location."""

    domains: ClassVar[dict[str, Domain]] = {"loc": REAL}

    def __init__(self, loc: object = 0.0, *, shape: tuple[int, ...] | None = None) -> None:
        super().__init__(shape=shape, loc=loc)

    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        return keys.uniform(shape)

    def transform(self, noise: torch.Tensor, loc: torch.Tensor) -> torch.Tensor:
        return loc + noise


#########################
#     Tests for Law     #
#########################


def test_law_repr() -> None:
    assert repr(Shift(1.0)) == "Shift(loc=1.0, shape=None)"


def test_law_inputs() -> None:
    assert list(Shift().inputs) == ["loc"]


def test_law_infer() -> None:
    assert Shift().infer({"loc": Var("int", (2,))}) == Var("float", (2,))


def test_law_infer_boolean_parameter() -> None:
    with pytest.raises(TypeError, match=r"`loc` of Shift cannot be boolean"):
        Shift().infer({"loc": Var("bool")})


def test_law_constant_boolean_parameter() -> None:
    with pytest.raises(TypeError, match=r"`loc` of Shift cannot be boolean"):
        Shift(True)


def test_law_constant_parameter_without_enough_dimensions() -> None:
    with pytest.raises(ValueError, match=r"`weights` of Categorical needs at least 1"):
        Categorical(1.0)


def test_law_check_kind_valid() -> None:
    Shift()._check_kind("loc", "int")


def test_law_check_kind_boolean() -> None:
    with pytest.raises(TypeError, match=r"`loc` of Shift cannot be boolean"):
        Shift()._check_kind("loc", "bool")


def test_law_check_ndim_valid() -> None:
    Categorical([1.0, 1.0])._check_ndim("weights", (2,))


def test_law_check_ndim_too_few() -> None:
    with pytest.raises(ValueError, match=r"needs at least 1 dimension\(s\)"):
        Categorical([1.0, 1.0])._check_ndim("weights", ())


@pytest.mark.parametrize(
    ("shape", "parameter", "expected"),
    [(None, (), ()), (None, (3,), (3,)), ((3,), (), (3,)), ((2, 3), (3,), (2, 3))],
)
def test_law_event_shape(
    shape: tuple[int, ...] | None, parameter: tuple[int, ...], expected: tuple[int, ...]
) -> None:
    assert Shift(shape=shape).event_shape({"loc": Var("float", parameter)}) == expected


def test_law_event_shape_incompatible() -> None:
    with pytest.raises(ValueError, match=r"cannot be broadcast"):
        Shift(shape=(2,)).event_shape({"loc": Var("float", (3,))})


def test_law_event_shape_larger_than_declared() -> None:
    with pytest.raises(ValueError, match=r"do not fit in the shape \(3,\)"):
        Shift(shape=(3,)).event_shape({"loc": Var("float", (2, 3))})


def test_law_sample_tensor_parameter() -> None:
    values = Shift(torch.tensor([0.0, 10.0])).sample(3, rng=1)
    assert torch.equal(values >= 10.0, torch.tensor([[False, True]] * 3))


def test_law_sample_aligns_the_examples() -> None:
    model = Model({"m": torch.tensor([0.0, 10.0]), "y": Shift("m", shape=(3, 2))})
    assert model.sample(4, rng=1)["y"].shape == (4, 3, 2)


def test_law_sample_default_dtype() -> None:
    assert Shift(1).sample(2).dtype == torch.float32


def test_law_sample_incorrect_constant() -> None:
    with pytest.raises(ValueError, match=r"`loc` values have to be finite"):
        Shift(float("nan"))


def test_law_sample_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"non-negative"):
        Shift(shape=(-1,))


def test_law_log_prob() -> None:
    with pytest.raises(NotImplementedError, match=r"Shift has no density"):
        Shift().log_prob(torch.zeros(1), torch.zeros(1))


def test_law_relations() -> None:
    assert Shift().relations(torch.zeros(1)) == []


def test_law_draw() -> None:
    keys = Keys((1, 2), torch.arange(3))
    values = Shift().draw((3,), [torch.full((3,), 2.0)], keys=keys)
    assert torch.all(values >= 2.0)


def test_law_align() -> None:
    aligned = Shift()._align("loc", torch.tensor([1, 2]), (3,))
    assert objects_are_equal(aligned, torch.tensor([[1, 1, 1], [2, 2, 2]]))


def test_law_check_values_constant_parameters() -> None:
    assert Shift()._check_values([torch.tensor(float("nan"))]) is None


def test_law_check_values_generated_parameter() -> None:
    with pytest.raises(ValueError, match=r"`loc` values have to be finite"):
        Shift("x")._check_values([torch.tensor(float("nan"))])


def test_law_check_constants() -> None:
    law = Shift()
    law._loc = law.inputs["loc"].resolve(float("inf"))
    with pytest.raises(ValueError, match=r"finite"):
        law._check_constants()


def test_law_parameter_domains() -> None:
    assert Shift().parameter_domains == {"loc": REAL}


def test_law_cast() -> None:
    assert Shift().cast(torch.tensor(1)).dtype == torch.float32


def test_law_core_shape() -> None:
    assert Shift().core_shape({}) == ()


def test_law_truncation() -> None:
    with pytest.raises(NotImplementedError, match=r"Shift cannot be truncated"):
        Shift().truncation(torch.zeros(1))


################################
#     Tests for Truncation     #
################################


def test_truncation_fields() -> None:
    truncation = Truncation(NORMAL, torch.neg, torch.abs)
    assert truncation == (NORMAL, torch.neg, torch.abs)


##################################
#     Tests for RejectionLaw     #
##################################


class Zeros(RejectionLaw):
    r"""Give zeros."""

    domains: ClassVar[dict[str, Domain]] = {}

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        return torch.zeros(shape, device=keys.device)


def test_rejection_law_sample() -> None:
    assert objects_are_equal(Zeros().sample(2), torch.zeros(2))


def test_rejection_law_not_reparameterized() -> None:
    assert not Zeros.reparameterized


def test_rejection_law_noise() -> None:
    with pytest.raises(
        NotImplementedError, match=r"Zeros is sampled by rejection: it has no noise"
    ):
        Zeros().noise((1,), keys=Keys((1, 2), torch.arange(1)))


def test_rejection_law_transform() -> None:
    with pytest.raises(NotImplementedError, match=r"it has no transform"):
        Zeros().transform(torch.zeros(1))


####################################
#     Tests for batch_log_prob     #
####################################


def test_law_batch_log_prob() -> None:
    law = Uniform(0.0, 2.0, axes="time")
    density = law.batch_log_prob(
        torch.ones(1, 2),
        {"low": torch.zeros(1), "high": torch.full((1,), 2.0)},
        {"low": Var("float"), "high": Var("float")},
        context=Context(1, CPU, Stream(1), length=2),
    )
    assert density.shape == (1, 2)


def test_law_batch_log_prob_no_density() -> None:
    with pytest.raises(NotImplementedError, match=r"Shift has no density"):
        Shift().batch_log_prob(
            torch.ones(1),
            {"loc": torch.zeros(1)},
            {"loc": Var("float")},
            context=Context(1, CPU, Stream(1)),
        )


#######################################
#     Tests for _broadcast_shapes     #
#######################################


def test_broadcast_shapes() -> None:
    assert _broadcast_shapes((2, 1), (3,), ()) == (2, 3)


def test_broadcast_shapes_none() -> None:
    assert _broadcast_shapes() == ()


def test_broadcast_shapes_incompatible() -> None:
    with pytest.raises(RuntimeError, match=r"[Ss]hape"):
        _broadcast_shapes((2,), (3,))


def test_law_draws() -> None:
    assert Uniform().draws


def test_law_has_density() -> None:
    assert Uniform().has_density


################################################
#     Tests for the noise computed in advance  #
################################################


def noise_context(num_examples: int = 2, **kwargs: object) -> Context:
    return Context(num_examples, torch.device("cpu"), Stream(1), **kwargs)


@pytest.mark.parametrize(
    ("var", "sizes", "count"),
    [
        (Var("float"), {}, 1),
        (Var("float", (3,)), {}, 3),
        # with one axis, each step is an example
        (Var("float", axes=("time",)), {"time": 5}, 1),
        (Var("float", (3,), axes=("time", "node")), {"time": 5, "node": 4}, 15),
    ],
)
def test_law_noise_request_count(var: Var, sizes: dict, count: int) -> None:
    request = Normal().noise_request(var, context=noise_context(sizes=sizes), stream=Stream(1))
    assert request.count == count


def test_law_noise_request_no_example() -> None:
    context = noise_context(0)
    assert Normal().noise_request(Var("float"), context=context, stream=Stream(1)) is None


class WiderNormal(Normal):
    pass


def test_law_noise_request_of_child_class() -> None:
    context = noise_context()
    assert WiderNormal().noise_request(Var("float"), context=context, stream=Stream(1)) is None


def test_law_draw_steps() -> None:
    values = {"mean": torch.zeros(2), "std": torch.ones(2)}
    variables = {"mean": Var("float"), "std": Var("float")}
    drawn = Normal().draw_steps(values, variables, 5, context=noise_context(), stream=Stream(1))
    assert objects_are_equal(drawn, noise_context().keys(Stream(1)).normal((2, 5)))


def test_law_check_values_deferred() -> None:
    law = Normal(std=Ref("std"))
    deferred: list = []
    law._check_values([torch.zeros(1), -torch.ones(1)], deferred)
    assert objects_are_equal(deferred, [torch.tensor(False)])


def test_rejection_law_check_values_is_not_deferred() -> None:
    law = Poisson(Ref("rate"))
    with pytest.raises(ValueError, match=r"rate"):
        law._check_values([-torch.ones(1)], [])


@pytest.mark.parametrize("loop", [None, {}])
def test_law_lower(loop: dict | None) -> None:
    variables = {"mean": Var("float"), "std": Var("float")}
    values = {"mean": torch.ones(3), "std": torch.full((3,), 2.0)}
    function = Normal().lower(
        ("mean", "std"),
        variables,
        context=Context(3, torch.device("cpu"), Stream(1), loop=None if loop is None else {}),
        stream=Stream(1),
    )
    expected = Normal().compute(
        values,
        variables,
        context=Context(3, torch.device("cpu"), Stream(1)),
        stream=Stream(1),
    )
    assert objects_are_equal(function(*values.values()), expected)


def test_law_lower_in_a_loop_draws_new_values_at_each_call() -> None:
    context = Context(3, torch.device("cpu"), Stream(1), loop={})
    variables = {"mean": Var("float"), "std": Var("float")}
    function = Normal().lower(("mean", "std"), variables, context=context, stream=Stream(1))
    first = function(torch.zeros(3), torch.ones(3))
    assert not torch.equal(first, function(torch.zeros(3), torch.ones(3)))


def test_law_draw_steps_with_a_parameter_per_step() -> None:
    variables = {"mean": Var("float"), "std": Var("float")}
    values = {"mean": torch.tensor([[0.0, 10.0, 20.0], [1.0, 2.0, 3.0]]), "std": torch.ones(2)}
    drawn = Normal().draw_steps(
        values, variables, 3, context=noise_context(), stream=Stream(1), per_step=("mean",)
    )
    base = Normal().draw_steps(
        {"mean": torch.zeros(2), "std": torch.ones(2)},
        variables,
        3,
        context=noise_context(),
        stream=Stream(1),
    )
    assert objects_are_allclose(drawn, base + values["mean"])


def test_law_draw_steps_checks_the_parameters() -> None:
    variables = {"mean": Var("float"), "std": Var("float")}
    values = {"mean": torch.zeros(2), "std": -torch.ones(2)}
    with pytest.raises(ValueError, match=r"std"):
        Normal(std=Ref("std")).draw_steps(
            values, variables, 3, context=noise_context(), stream=Stream(1)
        )


@pytest.mark.parametrize(
    ("law", "expected"), [(Normal(), True), (Poisson(), True), (NegativeBinomial(1.0, 0.5), False)]
)
def test_law_batches_steps(law: Law, expected: bool) -> None:
    assert law.batches_steps is expected

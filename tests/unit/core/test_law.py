from __future__ import annotations

from typing import ClassVar

import pytest
import torch
from coola.equality import objects_are_equal
from typing_extensions import override

from startorch.core import Law, Model, RejectionLaw, Stream, Truncation, Var
from startorch.core.expr import Context
from startorch.core.keys import Keys
from startorch.core.law import _broadcast_shapes
from startorch.laws import Categorical, Uniform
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

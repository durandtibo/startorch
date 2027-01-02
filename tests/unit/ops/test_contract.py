r"""Contract tests of every operation applied to expressions."""

from __future__ import annotations

import inspect

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import laws, ops
from startorch.core import Expr, Model, Op, Var

X = laws.Normal(shape=(3, 3))
SERIES = laws.Normal(shape=(3,), axes="time")
INT_SERIES = laws.Categorical(torch.ones(4), axes="time")
POSITIVE = laws.Uniform(0.1, 0.9, shape=(3, 3))
LABELS = laws.Categorical(torch.ones(4), shape=(3,))
FLAGS = laws.Bernoulli(shape=(3, 3))
UNIFORM = laws.Uniform(shape=(3, 3))
ROWS = laws.Uniform(shape=(3,))
OBSERVED = laws.Bernoulli(axes="time")

CASES: list[tuple[Op, list[Expr]]] = [
    (ops.Abs(), [X]),
    (ops.Acosh(), [X]),
    (ops.Add(), [X, laws.Normal(shape=(3,))]),
    (ops.Argmax(), [X]),
    (ops.Asinh(), [X]),
    (ops.Atan(), [X]),
    (ops.Atanh(), [POSITIVE]),
    (ops.AddOutliers(scale=2.0), [X, FLAGS, UNIFORM, FLAGS]),
    (ops.BlockMask(num_blocks=1, length=2), [SERIES, laws.Uniform(shape=(1,))]),
    (ops.CleanLabels(num_classes=4), [LABELS]),
    (ops.Cast("long"), [X]),
    (ops.Ceil(), [X]),
    (ops.Clamp(min_value=0.0), [LABELS]),
    (ops.Concat(), [X, X]),
    (ops.Cos(), [X]),
    (ops.Cosh(), [X]),
    (ops.Cumsum(), [INT_SERIES]),
    (ops.FractionalIntegration(0.4), [INT_SERIES]),
    (ops.ObservedMask(), [OBSERVED]),
    (ops.ObservedSteps(), [OBSERVED]),
    (ops.ObservedValues(), [SERIES, OBSERVED]),
    (ops.FullLike(0.5), [X]),
    (ops.Div(), [LABELS, LABELS]),
    (ops.Exp(), [X]),
    (ops.Expm1(), [X]),
    (ops.Floor(), [X]),
    (ops.Fmod(), [X, POSITIVE]),
    (ops.Frac(), [X]),
    (ops.Index([0]), [X]),
    (ops.Linear(), [X, X, laws.Normal()]),
    (ops.ReadRow(), [laws.Integer(0, 3), laws.Normal(shape=(3, 2))]),
    (ops.Softmax(), [laws.Normal(shape=(3,))]),
    (ops.Less(), [X, X]),
    (ops.LessEqual(), [X, X]),
    (ops.Log(), [POSITIVE]),
    (ops.Log1p(), [POSITIVE]),
    (ops.Logit(), [POSITIVE]),
    (ops.Lookup([[0.0, 1.0]]), [laws.Integer(0, 1, shape=(1,))]),
    (ops.Lut([5, 6, 7, 8]), [LABELS]),
    (ops.MaskSquare(num_mask=1), [X, ROWS, ROWS]),
    (ops.MatMul(), [X, X]),
    (ops.Mul(), [LABELS, X]),
    (ops.Ndtr(), [X]),
    (ops.Neg(), [LABELS]),
    (ops.Normalize(), [X]),
    (ops.Pow(2), [LABELS]),
    (ops.Quantize(step=0.5), [X]),
    (ops.Round(), [X]),
    (ops.Rsqrt(), [POSITIVE]),
    (ops.Sequential([ops.Abs(), ops.Sqrt()]), [X]),
    (ops.Sigmoid(), [X]),
    (ops.Sin(), [X]),
    (ops.Sinc(), [X]),
    (ops.Select(0), [X]),
    (ops.SetMissing(), [X, FLAGS]),
    (ops.ShiftLabels(num_classes=4), [LABELS, LABELS, ROWS]),
    (ops.SineWave(), [X, X, X, X]),
    (ops.Sinh(), [X]),
    (ops.Sort(), [INT_SERIES]),
    (ops.Sqrt(), [POSITIVE]),
    (ops.Stack(), [X, X]),
    (ops.Sub(), [X, LABELS]),
    (ops.Sum(), [X]),
    (
        ops.TakeRows(),
        [laws.Integer(0, 2, axes="time"), laws.Normal(shape=(2, 3))],
    ),
    (ops.Tan(), [X]),
    (ops.Tanh(), [X]),
    (ops.Threshold(), [X]),
    (ops.Where(), [laws.Bernoulli(), X, X]),
]


def make_input(kind: str, var: Var) -> Expr:
    # the integers are not 0, which is a data-dependent error of a divisor
    weights = torch.ones(2) if kind == "bool" else torch.tensor([0.0, 1.0, 1.0, 1.0])
    if kind == "float":
        return laws.Uniform(0.1, 0.9, shape=var.shape, axes=var.axes)
    labels = laws.Categorical(weights, shape=var.shape, axes=var.axes)
    return ops.Cast("bool")(labels) if kind == "bool" else labels


DTYPES = {"float": torch.float32, "int": torch.int64, "bool": torch.bool}


def ids(case: tuple[Op, list[Expr]]) -> str:
    return type(case[0]).__name__


def make_model(operation: Op, inputs: list[Expr]) -> Model:
    return Model({"y": operation(*inputs)})


def sizes_of(model: Model) -> dict[str, int] | None:
    return {"time": 5} if any(var.axes for var in model.schema.values()) else None


def test_every_operation_has_a_case() -> None:
    public = {
        name
        for name in ops.__all__
        if inspect.isclass(getattr(ops, name)) and not inspect.isabstract(getattr(ops, name))
    }
    assert {type(case[0]).__name__ for case in CASES} == public


@pytest.mark.parametrize("num_examples", [0, 1, 4])
@pytest.mark.parametrize("case", CASES, ids=ids)
def test_operation_matches_schema(case: tuple[Op, list[Expr]], num_examples: int) -> None:
    model = make_model(*case)
    batch = model.sample(num_examples, sizes=sizes_of(model), rng=1)
    assert [value.shape for value in batch.values()] == [
        (num_examples, *([5] if var.axes else []), *var.shape) for var in model.schema.values()
    ]


@pytest.mark.parametrize("case", CASES, ids=ids)
def test_operation_does_not_modify_its_inputs(case: tuple[Op, list[Expr]]) -> None:
    operation, inputs = case
    model = Model({f"x{i}": expr for i, expr in enumerate(inputs)})
    values = list(model.sample(3, sizes=sizes_of(model), rng=1).values())
    expected = [value.clone() for value in values]
    operation.apply(*values)
    assert objects_are_equal(values, expected)


@pytest.mark.parametrize("case", CASES, ids=ids)
def test_operation_configuration(case: tuple[Op, list[Expr]]) -> None:
    model = make_model(*case)
    resolved = Model.resolve(model.to_config())
    assert objects_are_equal(
        resolved.sample(3, sizes=sizes_of(model), rng=1),
        model.sample(3, sizes=sizes_of(model), rng=1),
        equal_nan=True,
    )


@pytest.mark.parametrize("kinds", ["float", "int", "bool", "float-int", "int-bool", "bool-float"])
@pytest.mark.parametrize("case", CASES, ids=ids)
def test_operation_kinds(case: tuple[Op, list[Expr]], kinds: str) -> None:
    operation, inputs = case
    names = kinds.split("-")
    model = Model({f"x{i}": expr for i, expr in enumerate(inputs)})
    variables = [
        make_input(names[i % len(names)], var) for i, var in enumerate(model.schema.values())
    ]
    # an operation either rejects the kinds when the model is built or
    # gives the data types that the schema describes
    try:
        built = make_model(operation, variables)
    except (TypeError, ValueError):
        return
    batch = built.sample(3, sizes=sizes_of(built), rng=2)
    assert [value.dtype for value in batch.values()] == [
        DTYPES[var.kind] for var in built.schema.values()
    ]

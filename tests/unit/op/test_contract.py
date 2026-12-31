r"""Contract tests of every operation applied to expressions."""

from __future__ import annotations

import inspect

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import laws, op
from startorch.core import Apply, Expr, Model, Op

X = laws.Normal(shape=(3, 3))
SERIES = laws.Normal(shape=(3,), time=True)
INT_SERIES = laws.Categorical(torch.ones(4), time=True)
POSITIVE = laws.Uniform(0.1, 0.9, shape=(3, 3))
LABELS = laws.Categorical(torch.ones(4), shape=(3,))

CASES: list[tuple[Op, list[Expr]]] = [
    (op.MLP(3, 4, 2, seed=1), [X]),
    (op.Abs(), [X]),
    (op.Acosh(), [X]),
    (op.Add(), [X, laws.Normal(shape=(3,))]),
    (op.Affine(3, 2, seed=1), [X]),
    (op.Argmax(), [X]),
    (op.Asinh(), [X]),
    (op.Atan(), [X]),
    (op.Atanh(), [POSITIVE]),
    (op.BlockMissing(num_blocks=1, length=2), [SERIES]),
    (op.Cast("long"), [X]),
    (op.Ceil(), [X]),
    (op.Clamp(min_value=0.0), [LABELS]),
    (op.Concat(), [X, X]),
    (op.Cos(), [X]),
    (op.Cosh(), [X]),
    (op.Cumsum(), [INT_SERIES]),
    (op.Div(), [LABELS, LABELS]),
    (op.Exp(), [X]),
    (op.Expm1(), [X]),
    (op.Floor(), [X]),
    (op.Fmod(), [X, POSITIVE]),
    (op.Frac(), [X]),
    (op.LabelNoise(num_classes=4, rate=0.5), [LABELS]),
    (op.Linear(), [X, X, laws.Normal()]),
    (op.LessEqual(), [X, X]),
    (op.Log(), [POSITIVE]),
    (op.Log1p(), [POSITIVE]),
    (op.Logit(), [POSITIVE]),
    (op.Lookup([[0.0, 1.0]]), [laws.Integer(0, 1, shape=(1,))]),
    (op.Lut([5, 6, 7, 8]), [LABELS]),
    (op.MaskSquare(num_mask=1), [X]),
    (op.MatMul(), [X, X]),
    (op.MissingValues(rate=0.5), [X]),
    (op.Mul(), [LABELS, X]),
    (op.Ndtr(), [X]),
    (op.Neg(), [LABELS]),
    (op.Normalize(), [X]),
    (op.Outliers(rate=0.5, scale=2.0), [X]),
    (op.Pow(2), [LABELS]),
    (op.Quantize(step=0.5), [X]),
    (op.Round(), [X]),
    (op.Rsqrt(), [POSITIVE]),
    (op.SampleExponential(), [POSITIVE]),
    (op.SamplePoisson(), [POSITIVE]),
    (op.Sequential([op.Abs(), op.Sqrt()]), [X]),
    (op.Sigmoid(), [X]),
    (op.Sin(), [X]),
    (op.Sinc(), [X]),
    (op.Select(0), [X]),
    (op.SineWave(), [X, X, X, X]),
    (op.Sinh(), [X]),
    (op.Sort(), [INT_SERIES]),
    (op.Sqrt(), [POSITIVE]),
    (op.Stack(), [X, X]),
    (op.Sub(), [X, LABELS]),
    (op.Sum(), [X]),
    (op.Tan(), [X]),
    (op.Tanh(), [X]),
    (op.Threshold(), [X]),
    (op.Where(), [laws.Bernoulli(), X, X]),
]


def ids(case: tuple[Op, list[Expr]]) -> str:
    return type(case[0]).__name__


def make_model(operation: Op, inputs: list[Expr]) -> Model:
    outputs = operation(*inputs)
    if isinstance(outputs, Apply):
        outputs = (outputs,)
    return Model({f"y{i}": output for i, output in enumerate(outputs)})


def length_of(model: Model) -> int | None:
    return 5 if any(var.time for var in model.schema.values()) else None


def test_every_operation_has_a_case() -> None:
    public = {
        name
        for name in op.__all__
        if inspect.isclass(getattr(op, name)) and not inspect.isabstract(getattr(op, name))
    }
    assert {type(case[0]).__name__ for case in CASES} == public


@pytest.mark.parametrize("num_examples", [0, 1, 4])
@pytest.mark.parametrize("case", CASES, ids=ids)
def test_operation_matches_schema(case: tuple[Op, list[Expr]], num_examples: int) -> None:
    model = make_model(*case)
    batch = model.sample(num_examples, length=length_of(model), rng=1)
    assert [value.shape for value in batch.values()] == [
        (num_examples, *([5] if var.time else []), *var.shape) for var in model.schema.values()
    ]


@pytest.mark.parametrize("case", CASES, ids=ids)
def test_operation_configuration(case: tuple[Op, list[Expr]]) -> None:
    model = make_model(*case)
    resolved = Model.resolve(model.to_config())
    assert objects_are_equal(
        resolved.sample(3, length=length_of(model), rng=1),
        model.sample(3, length=length_of(model), rng=1),
        equal_nan=True,
    )

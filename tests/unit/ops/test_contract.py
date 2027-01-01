r"""Contract tests of every operation applied to expressions."""

from __future__ import annotations

import inspect

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import laws, ops
from startorch.core import Apply, Expr, Model, Op

X = laws.Normal(shape=(3, 3))
SERIES = laws.Normal(shape=(3,), time=True)
INT_SERIES = laws.Categorical(torch.ones(4), time=True)
POSITIVE = laws.Uniform(0.1, 0.9, shape=(3, 3))
LABELS = laws.Categorical(torch.ones(4), shape=(3,))

CASES: list[tuple[Op, list[Expr]]] = [
    (ops.MLP(3, 4, 2, seed=1), [X]),
    (ops.Abs(), [X]),
    (ops.Acosh(), [X]),
    (ops.Add(), [X, laws.Normal(shape=(3,))]),
    (ops.Affine(3, 2, seed=1), [X]),
    (ops.Argmax(), [X]),
    (ops.Asinh(), [X]),
    (ops.Atan(), [X]),
    (ops.Atanh(), [POSITIVE]),
    (ops.BlockMissing(num_blocks=1, length=2), [SERIES]),
    (ops.Cast("long"), [X]),
    (ops.Ceil(), [X]),
    (ops.Clamp(min_value=0.0), [LABELS]),
    (ops.Concat(), [X, X]),
    (ops.Cos(), [X]),
    (ops.Cosh(), [X]),
    (ops.Cumsum(), [INT_SERIES]),
    (ops.Div(), [LABELS, LABELS]),
    (ops.Exp(), [X]),
    (ops.Expm1(), [X]),
    (ops.Floor(), [X]),
    (ops.Fmod(), [X, POSITIVE]),
    (ops.Frac(), [X]),
    (ops.IrregularSampling(), [SERIES]),
    (ops.LabelNoise(num_classes=4, rate=0.5), [LABELS]),
    (ops.Linear(), [X, X, laws.Normal()]),
    (ops.LessEqual(), [X, X]),
    (ops.Log(), [POSITIVE]),
    (ops.Log1p(), [POSITIVE]),
    (ops.Logit(), [POSITIVE]),
    (ops.Lookup([[0.0, 1.0]]), [laws.Integer(0, 1, shape=(1,))]),
    (ops.Lut([5, 6, 7, 8]), [LABELS]),
    (ops.MaskSquare(num_mask=1), [X]),
    (ops.MatMul(), [X, X]),
    (ops.MissingValues(rate=0.5), [X]),
    (ops.Mul(), [LABELS, X]),
    (ops.Ndtr(), [X]),
    (ops.Neg(), [LABELS]),
    (ops.Normalize(), [X]),
    (ops.Outliers(rate=0.5, scale=2.0), [X]),
    (ops.Pow(2), [LABELS]),
    (ops.Quantize(step=0.5), [X]),
    (ops.Round(), [X]),
    (ops.Rsqrt(), [POSITIVE]),
    (ops.Sequential([ops.Abs(), ops.Sqrt()]), [X]),
    (ops.Sigmoid(), [X]),
    (ops.Sin(), [X]),
    (ops.Sinc(), [X]),
    (ops.Select(0), [X]),
    (ops.SineWave(), [X, X, X, X]),
    (ops.Sinh(), [X]),
    (ops.Sort(), [INT_SERIES]),
    (ops.Sqrt(), [POSITIVE]),
    (ops.Stack(), [X, X]),
    (ops.Sub(), [X, LABELS]),
    (ops.Sum(), [X]),
    (ops.Tan(), [X]),
    (ops.Tanh(), [X]),
    (ops.Threshold(), [X]),
    (ops.Where(), [laws.Bernoulli(), X, X]),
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
        for name in ops.__all__
        if inspect.isclass(getattr(ops, name)) and not inspect.isabstract(getattr(ops, name))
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
def test_operation_does_not_modify_its_inputs(case: tuple[Op, list[Expr]]) -> None:
    operation, inputs = case
    model = Model({f"x{i}": expr for i, expr in enumerate(inputs)})
    values = list(model.sample(3, length=length_of(model), rng=1).values())
    expected = [value.clone() for value in values]
    operation.apply(*values, rng=1)
    assert objects_are_equal(values, expected)


@pytest.mark.parametrize("case", CASES, ids=ids)
def test_operation_configuration(case: tuple[Op, list[Expr]]) -> None:
    model = make_model(*case)
    resolved = Model.resolve(model.to_config())
    assert objects_are_equal(
        resolved.sample(3, length=length_of(model), rng=1),
        model.sample(3, length=length_of(model), rng=1),
        equal_nan=True,
    )

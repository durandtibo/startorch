r"""Smoke and contract tests of every public class.

Each class is built from a configuration made of plain data. A new class
without a case fails ``test_every_class_has_a_case``.
"""

from __future__ import annotations

import copy
import importlib
import inspect
import json
import multiprocessing
from functools import partial
from typing import TYPE_CHECKING, Any

import pytest
import torch
from coola.equality import objects_are_equal
from coola.factory.config import OBJECT_TARGET
from coola.random import make_torch_generator
from coola.utils.tensor import is_cuda_available, is_mps_available

from startorch.compose import Node
from startorch.core import Component, Generator, Op, Transformer
from startorch.example.tabular import make_uniform_blobs, make_uniform_linear_regression

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

DEVICES = [
    pytest.param("cuda", marks=pytest.mark.skipif(not is_cuda_available(), reason="Requires CUDA")),
    pytest.param("mps", marks=pytest.mark.skipif(not is_mps_available(), reason="Requires MPS")),
]
# The cases that need an operation or a data type that torch does not support on MPS.
MPS_UNSUPPORTED = {"tensor.Integer", "tensor.Normal"}  # float64: integers and truncation
PACKAGES = [
    "compose",
    "core",
    "op",
    "tensor",
    "sequence",
    "example",
    "example.tabular",
    "example.task",
    "example.timeseries",
    "transformer",
]


def config(name: str, **kwargs: Any) -> dict:
    return {OBJECT_TARGET: f"startorch.{name}", **kwargs}


UNIFORM = config("tensor.Uniform")
FIELDS = config("compose.Graph", nodes={"value": UNIFORM, "time": UNIFORM})

TENSOR_GENERATORS = {
    "compose.Map": {"op": config("op.Add"), "generators": [UNIFORM, 1.0]},
    "compose.Vanilla": {"data": [[1.0] * 8] * 4},
    "compose.Choice": {"generators": [0.0, 1.0]},
    "compose.Periodic": {"generator": UNIFORM, "period": 2},
    "compose.Transform": {"generator": UNIFORM, "transformer": config("op.Round")},
    "compose.VariableLength": {"generator": UNIFORM, "seq_len": 2},
    "tensor.AsinhUniform": {"low": 1.0, "high": 2.0},
    "tensor.Cauchy": {},
    "tensor.Exponential": {},
    "tensor.Eye": {},
    "core.Full": {"value": 1.0},
    "tensor.HalfCauchy": {},
    "tensor.HalfNormal": {},
    "tensor.Integer": {"low": 0, "high": 3},
    "tensor.LogNormal": {},
    "tensor.LogUniform": {"low": 1.0, "high": 2.0},
    "tensor.Multinomial": {"weights": [1.0, 2.0]},
    "tensor.Normal": {"min_value": -1.0, "max_value": 1.0},
    "tensor.Permutation": {},
    "tensor.Poisson": {},
    "tensor.Shaped": {"generator": UNIFORM, "feature_size": 2},
    "tensor.Uniform": {},
    "sequence.Arange": {},
    "sequence.AutoRegressive": {
        "value": UNIFORM,
        "coefficient": UNIFORM,
        "noise": UNIFORM,
        "order": 2,
        "max_abs_value": 5.0,
    },
    "sequence.Cat": {"generators": [0.0, UNIFORM], "changepoints": [0]},
    "sequence.Constant": {"generator": UNIFORM},
    "sequence.Cumsum": {"generator": UNIFORM},
    "sequence.Markov": {"transition": [[1, 1], [1, 1]]},
    "sequence.Sort": {"generator": UNIFORM},
    "sequence.Wiener": {},
    "tensor.Bernoulli": {},
    "tensor.Binomial": {"num_trials": 5},
    "tensor.NegativeBinomial": {},
    "tensor.Beta": {},
    "tensor.Gamma": {},
    "tensor.StudentT": {"df": 3.0},
    "tensor.Laplace": {},
    "tensor.Weibull": {},
    "tensor.Pareto": {},
    "tensor.MultivariateNormal": {},
    "tensor.Dirichlet": {},
    "tensor.LowRank": {"factor": UNIFORM, "rank": 2},
    "sequence.Arma": {"ar": [0.5], "ma": [0.5]},
    "sequence.PoissonProcess": {},
    "sequence.Garch": {},
    "sequence.OrnsteinUhlenbeck": {},
    "sequence.ColoredNoise": {},
    "sequence.LogisticMap": {},
    "sequence.HawkesProcess": {},
}

NODE = config(
    "compose.Node",
    parents=["z"],
    op=config("op.Affine", in_size=3, out_size=2, seed=1),
    noise=UNIFORM,
)

EXAMPLE_GENERATORS = {
    "compose.Choice": {"generators": [FIELDS, FIELDS]},
    "compose.Merge": {"generators": [FIELDS, FIELDS]},
    "compose.Periodic": {"generator": FIELDS, "period": 2},
    "compose.Transform": {
        "generator": FIELDS,
        "transformer": config("transformer.Remove", keys=["missing"], missing_ok=True),
    },
    "compose.Union": {"generators": [FIELDS]},
    "compose.Vanilla": {"data": {"value": [[1.0] * 16] * 4}},
    "compose.VariableLength": {"generator": FIELDS, "seq_len": 2},
    "example.tabular.BlobsClassification": {"centers": [[0.0, 0.0], [1.0, 1.0]]},
    "example.tabular.CirclesClassification": {"noise_std": 0.1},
    "example.tabular.Friedman1Regression": {},
    "example.tabular.Friedman2Regression": {},
    "example.tabular.Friedman3Regression": {},
    "example.tabular.HypercubeClassification": {"num_classes": 2, "feature_size": 3},
    "example.tabular.LinearRegression": {"weights": [1.0, 2.0]},
    "example.tabular.MoonsClassification": {"noise_std": 0.1},
    "example.tabular.SparseUncorrelated": {},
    "example.tabular.SwissRoll": {"hole": True},
    "compose.Graph": {
        "nodes": {"z": config("tensor.Shaped", generator=UNIFORM, feature_size=3), "y": NODE}
    },
    "example.tabular.Classification": {"seed": 1},
    "example.task.Copy": {"min_length": 1},
    "example.tabular.Survival": {"seed": 1},
    "example.task.Parentheses": {},
    "example.tabular.SpiralsClassification": {},
    "example.task.Reverse": {},
    "example.tabular.CheckerboardClassification": {},
    "example.task.SortTask": {},
    "example.tabular.SCurve": {},
    "example.task.Adding": {},
    "example.tabular.MultiLabel": {"seed": 1},
    "example.task.Arithmetic": {},
    "example.tabular.Ranking": {"seed": 1},
    "example.timeseries.Lorenz": {},
    "example.task.NGram": {"seed": 1},
    "example.tabular.Interactions": {"seed": 1},
    "example.timeseries.VectorAutoRegressive": {"coefficients": [[0.5, 0.1], [0.0, 0.5]]},
    "example.task.KeyValueRecall": {"num_pairs": 2},
    "example.tabular.Anomaly": {"seed": 1},
    "example.timeseries.ChangePoints": {},
}

OPS = {
    "op.Add": {},
    "op.Mul": {},
    "op.Sub": {},
    "op.Div": {},
    "op.Fmod": {},
    "op.Linear": {},
    "op.SineWave": {},
    "op.Cast": {"dtype": "float32"},
    "op.Clamp": {"min_value": 0.0},
    "op.SampleExponential": {},
    "op.Logit": {},
    "op.Lut": {"weights": [1.0, 2.0]},
    "op.MaskSquare": {"num_mask": 1},
    "op.Normalize": {},
    "op.SamplePoisson": {},
    "op.Pow": {"exponent": 2.0},
    "op.Round": {},
    "op.Sequential": {"ops": [config("op.Round")]},
    "op.Affine": {"in_size": 3, "out_size": 2, "seed": 1},
    "op.MLP": {"in_size": 3, "hidden_size": 4, "out_size": 2, "seed": 1},
    "op.Argmax": {},
    "op.Threshold": {},
    "op.Lookup": {"table": [[1.0, 2.0], [3.0, 4.0]]},
    "op.Abs": {},
    "op.Acosh": {},
    "op.Asinh": {},
    "op.Atanh": {},
    "op.Ceil": {},
    "op.Cos": {},
    "op.Cosh": {},
    "op.Exp": {},
    "op.Expm1": {},
    "op.Floor": {},
    "op.Frac": {},
    "op.Log": {},
    "op.Log1p": {},
    "op.Neg": {},
    "op.Rsqrt": {},
    "op.Sigmoid": {},
    "op.Sin": {},
    "op.Sinc": {},
    "op.Sinh": {},
    "op.Sqrt": {},
    "op.Tan": {},
    "op.Tanh": {},
}

EXAMPLE_TRANSFORMERS = {
    "transformer.Apply": {"op": config("op.Round"), "input_keys": ["a"], "output_key": "c"},
    "transformer.Remove": {"keys": ["a"]},
    "transformer.Select": {"keys": ["a"]},
    "transformer.Sequential": {
        "transformers": [config("transformer.Remove", keys=["missing"], missing_ok=True)]
    },
    "transformer.MissingValues": {"key": "a", "rate": 0.5},
    "transformer.BlockMissing": {"key": "a", "num_blocks": 1, "length": 2},
    "transformer.Outliers": {"key": "a", "rate": 0.5, "scale": 2.0},
    "transformer.LabelNoise": {"key": "a", "num_classes": 3, "rate": 0.5},
    "transformer.AdditiveNoise": {"key": "a", "generator": UNIFORM},
    "transformer.Quantize": {"key": "a", "step": 0.5},
    "transformer.Drift": {"key": "a", "generator": UNIFORM},
}

# The generators whose values are not of the default floating data type.
LONG_VALUES = {"tensor.Integer", "tensor.Multinomial", "sequence.Markov", "sequence.Arange"}


def make(cases: dict, name: str) -> Any:
    base = {
        id(OPS): Op,
        id(TENSOR_GENERATORS): Generator,
        id(EXAMPLE_GENERATORS): Generator,
        id(EXAMPLE_TRANSFORMERS): Transformer,
    }[id(cases)]
    return base.resolve(config(name, **cases[name]))


def send_to_process(obj: Any) -> Any:
    r"""Pickle and unpickle an object through a ``multiprocessing``
    pipe, like an object sent to a worker process."""
    receiver, sender = multiprocessing.Pipe(duplex=False)
    with receiver, sender:
        sender.send(obj)
        return receiver.recv()


# The shape of the inputs of the operations on matrices or of features.
def op_inputs(name: str) -> list[torch.Tensor]:
    r"""Make the inputs of an operation."""
    if name in {"op.Lut", "op.Lookup"}:
        return [torch.tensor([[0], [1], [0]])]
    num_inputs = {"op.Sub": 2, "op.Div": 2, "op.Fmod": 2, "op.Linear": 3, "op.SineWave": 4}
    return [torch.full((3, 3), 0.5) for _ in range(num_inputs.get(name, 1))]


def example_input(name: str) -> dict[str, torch.Tensor]:
    if name == "transformer.LabelNoise":
        return {"a": torch.tensor([0, 1]), "b": torch.tensor([1, 2])}
    if name in {"transformer.BlockMissing", "transformer.Drift"}:
        return {"a": torch.ones(2, 4), "b": torch.ones(2, 4)}
    return {"a": torch.ones(2), "b": torch.ones(2)}


@pytest.mark.parametrize("size", [(2, 16), (0, 16)])
@pytest.mark.parametrize("name", EXAMPLE_GENERATORS)
def test_example_generator_keys(name: str, size: tuple[int, ...]) -> None:
    generator = make(EXAMPLE_GENERATORS, name)
    size = size[: generator.max_ndim]
    assert set(generator.generate(size, rng=make_torch_generator(1))) == set(generator.keys)


@pytest.mark.parametrize("name", EXAMPLE_TRANSFORMERS)
def test_example_transformer_out_keys(name: str) -> None:
    transformer = make(EXAMPLE_TRANSFORMERS, name)
    data = example_input(name)
    output = transformer.transform(data, rng=make_torch_generator(1))
    assert set(output) == set(transformer.out_keys(tuple(data)))


def test_every_class_has_a_case() -> None:
    public = set()
    for package in PACKAGES:
        module = importlib.import_module(f"startorch.{package}")
        public.update(
            f"{package}.{name}"
            for name in module.__all__
            if inspect.isclass(obj := getattr(module, name))
            and issubclass(obj, Component)
            and not inspect.isabstract(obj)
            and obj is not Node
            and obj is not Component
        )
    assert public == {
        *OPS,
        *TENSOR_GENERATORS,
        *EXAMPLE_GENERATORS,
        *EXAMPLE_TRANSFORMERS,
    }


################################
#     Tensor generators        #
################################


@pytest.mark.parametrize("size", [(4, 8), (0, 8), (4, 0)])
@pytest.mark.parametrize("name", TENSOR_GENERATORS)
def test_tensor_generator_shape(name: str, size: tuple[int, ...]) -> None:
    if name in {"tensor.Eye", "tensor.Permutation"}:
        size = (size[0], size[0])
    values = make(TENSOR_GENERATORS, name).generate(size, rng=make_torch_generator(1))
    assert values.shape[:2] == size


@pytest.mark.parametrize("name", TENSOR_GENERATORS)
def test_tensor_generator_values(name: str) -> None:
    values = make(TENSOR_GENERATORS, name).generate((4, 4), rng=make_torch_generator(1))
    dtype = torch.long if name in LONG_VALUES else torch.float32
    assert (values.dtype, bool(values.isfinite().all())) == (dtype, True)


@pytest.mark.parametrize("name", TENSOR_GENERATORS)
def test_tensor_generator_same_seed(name: str) -> None:
    generator = make(TENSOR_GENERATORS, name)
    assert objects_are_equal(
        generator.generate((4, 4), rng=make_torch_generator(1)),
        generator.generate((4, 4), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("name", TENSOR_GENERATORS)
def test_tensor_generator_output_is_owned_by_caller(name: str) -> None:
    generator = make(TENSOR_GENERATORS, name)
    values = generator.generate((4, 4), rng=make_torch_generator(1))
    expected = values.clone()
    values.fill_(7)
    assert objects_are_equal(generator.generate((4, 4), rng=make_torch_generator(1)), expected)


@pytest.mark.parametrize("size", [(-1, 8), (4, -1)])
@pytest.mark.parametrize("name", TENSOR_GENERATORS)
def test_tensor_generator_negative_size(name: str, size: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"non-negative"):
        make(TENSOR_GENERATORS, name).generate(size)


################################
#     Example generators       #
################################


@pytest.mark.parametrize("size", [(4, 8), (0, 8)])
@pytest.mark.parametrize("name", EXAMPLE_GENERATORS)
def test_example_generator_shape(name: str, size: tuple[int, ...]) -> None:
    data = make(EXAMPLE_GENERATORS, name).generate(size, rng=make_torch_generator(1))
    assert {value.shape[0] for value in data.values()} == {size[0]}


@pytest.mark.parametrize("name", EXAMPLE_GENERATORS)
def test_example_generator_dtype(name: str) -> None:
    data = make(EXAMPLE_GENERATORS, name).generate((4, 8), rng=make_torch_generator(1))
    # the padding mask is the only boolean key
    assert {value.dtype for key, value in data.items() if key != "mask"} <= {
        torch.float32,
        torch.long,
    }


@pytest.mark.parametrize("name", EXAMPLE_GENERATORS)
def test_example_generator_finite(name: str) -> None:
    data = make(EXAMPLE_GENERATORS, name).generate((4, 8), rng=make_torch_generator(1))
    assert all(bool(value.isfinite().all()) for value in data.values())


@pytest.mark.parametrize("name", EXAMPLE_GENERATORS)
def test_example_generator_same_seed(name: str) -> None:
    assert objects_are_equal(
        make(EXAMPLE_GENERATORS, name).generate((4, 8), rng=make_torch_generator(1)),
        make(EXAMPLE_GENERATORS, name).generate((4, 8), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("name", EXAMPLE_GENERATORS)
def test_example_generator_output_is_owned_by_caller(name: str) -> None:
    generator = make(EXAMPLE_GENERATORS, name)
    data = generator.generate((4, 8), rng=make_torch_generator(1))
    expected = copy.deepcopy(data)
    for value in data.values():
        value.fill_(7)
    assert objects_are_equal(generator.generate((4, 8), rng=make_torch_generator(1)), expected)


@pytest.mark.parametrize("size", [(-1, 8), (4, -1)])
@pytest.mark.parametrize("name", EXAMPLE_GENERATORS)
def test_example_generator_negative_size(name: str, size: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"non-negative"):
        make(EXAMPLE_GENERATORS, name).generate(size)


################################
#     Transformers             #
################################


@pytest.mark.parametrize("name", EXAMPLE_TRANSFORMERS)
def test_example_transformer_does_not_change_input(name: str) -> None:
    data = example_input(name)
    make(EXAMPLE_TRANSFORMERS, name).transform(data, rng=make_torch_generator(1))
    assert objects_are_equal(data, example_input(name))


################################
#     Configurations           #
################################


def rebuild(obj: Component) -> Component:
    r"""Build an object from the JSON configuration of another one."""
    return type(obj).resolve(json.loads(json.dumps(obj.to_config())))


@pytest.mark.parametrize("name", TENSOR_GENERATORS)
def test_tensor_generator_to_config(name: str) -> None:
    generator = make(TENSOR_GENERATORS, name)
    assert objects_are_equal(
        rebuild(generator).generate((4, 4), rng=make_torch_generator(1)),
        generator.generate((4, 4), rng=make_torch_generator(1)),
        equal_nan=True,
    )


@pytest.mark.parametrize("name", EXAMPLE_GENERATORS)
def test_example_generator_to_config(name: str) -> None:
    generator = make(EXAMPLE_GENERATORS, name)
    assert objects_are_equal(
        rebuild(generator).generate((4, 8), rng=make_torch_generator(1)),
        generator.generate((4, 8), rng=make_torch_generator(1)),
        equal_nan=True,
    )


@pytest.mark.parametrize("name", EXAMPLE_TRANSFORMERS)
def test_example_transformer_to_config(name: str) -> None:
    transformer = make(EXAMPLE_TRANSFORMERS, name)
    assert objects_are_equal(
        rebuild(transformer).transform(example_input(name), rng=make_torch_generator(1)),
        transformer.transform(example_input(name), rng=make_torch_generator(1)),
        equal_nan=True,
    )


################################
#     Pickle                   #
################################


@pytest.mark.parametrize("name", TENSOR_GENERATORS)
def test_tensor_generator_pickle(name: str) -> None:
    generator = make(TENSOR_GENERATORS, name)
    restored = send_to_process(generator)
    assert objects_are_equal(
        restored.generate((4, 4), rng=make_torch_generator(1)),
        generator.generate((4, 4), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("name", EXAMPLE_GENERATORS)
def test_example_generator_pickle(name: str) -> None:
    generator = make(EXAMPLE_GENERATORS, name)
    restored = send_to_process(generator)
    assert objects_are_equal(
        restored.generate((4, 8), rng=make_torch_generator(1)),
        generator.generate((4, 8), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("name", EXAMPLE_TRANSFORMERS)
def test_example_transformer_pickle(name: str) -> None:
    transformer = make(EXAMPLE_TRANSFORMERS, name)
    restored = send_to_process(transformer)
    data = example_input(name)
    assert objects_are_equal(
        restored.transform(data, rng=make_torch_generator(1)),
        transformer.transform(data, rng=make_torch_generator(1)),
        equal_nan=True,
    )


################################
#     Devices                  #
################################


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", TENSOR_GENERATORS)
def test_tensor_generator_device(name: str, device: str) -> None:
    if device == "mps" and name in MPS_UNSUPPORTED:
        pytest.skip("torch does not support float64 on MPS")
    values = make(TENSOR_GENERATORS, name).generate(
        (4, 4), rng=make_torch_generator(1, device=device)
    )
    assert values.device.type == device


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", EXAMPLE_GENERATORS)
def test_example_generator_device(name: str, device: str) -> None:
    data = make(EXAMPLE_GENERATORS, name).generate(
        (4, 8), rng=make_torch_generator(1, device=device)
    )
    assert {value.device.type for value in data.values()} == {device}


@pytest.fixture(params=DEVICES)
def default_device(request: pytest.FixtureRequest) -> Iterator[str]:
    torch.set_default_device(request.param)
    yield request.param
    torch.set_default_device(None)


@pytest.mark.parametrize("name", TENSOR_GENERATORS)
def test_tensor_generator_default_device(name: str, default_device: str) -> None:
    if default_device == "mps" and name in MPS_UNSUPPORTED:
        pytest.skip("torch does not support float64 on MPS")
    values = make(TENSOR_GENERATORS, name).generate((4, 4))
    assert values.device.type == default_device


@pytest.mark.parametrize("name", TENSOR_GENERATORS)
def test_tensor_generator_cpu_rng_default_device(name: str, default_device: str) -> None:
    if default_device == "mps" and name in MPS_UNSUPPORTED:
        pytest.skip("torch does not support float64 on MPS")
    values = make(TENSOR_GENERATORS, name).generate(
        (4, 4), rng=make_torch_generator(1, device="cpu")
    )
    assert values.device.type == "cpu"


@pytest.mark.parametrize("name", EXAMPLE_GENERATORS)
def test_example_generator_default_device(name: str, default_device: str) -> None:
    data = make(EXAMPLE_GENERATORS, name).generate((4, 8))
    assert {value.device.type for value in data.values()} == {default_device}


@pytest.mark.usefixtures("default_device")
@pytest.mark.parametrize("name", EXAMPLE_GENERATORS)
def test_example_generator_cpu_rng_default_device(name: str) -> None:
    data = make(EXAMPLE_GENERATORS, name).generate(
        (4, 8), rng=make_torch_generator(1, device="cpu")
    )
    assert {value.device.type for value in data.values()} == {"cpu"}


@pytest.mark.usefixtures("default_device")
@pytest.mark.parametrize(
    "factory",
    [
        partial(make_uniform_blobs, random_seed=1),
        partial(make_uniform_linear_regression, random_seed=1),
    ],
)
def test_seeded_factory_default_device(factory: Callable) -> None:
    assert factory().generate((8,))["feature"].shape[0] == 8


################################
#     Operations                 #
################################


@pytest.mark.parametrize("name", OPS)
def test_op_values(name: str) -> None:
    out = make(OPS, name).apply(*op_inputs(name), rng=make_torch_generator(1))
    assert (out.shape[0], bool(out.isfinite().all()) or name == "op.Acosh") == (3, True)


@pytest.mark.parametrize("name", OPS)
def test_op_output_does_not_share_input(name: str) -> None:
    inputs = op_inputs(name)
    make(OPS, name).apply(*inputs, rng=make_torch_generator(1)).fill_(7)
    assert objects_are_equal(inputs, op_inputs(name))


@pytest.mark.parametrize("name", OPS)
def test_op_to_config(name: str) -> None:
    op = make(OPS, name)
    assert objects_are_equal(
        rebuild(op).apply(*op_inputs(name), rng=make_torch_generator(1)),
        op.apply(*op_inputs(name), rng=make_torch_generator(1)),
        equal_nan=True,
    )


@pytest.mark.parametrize("name", OPS)
def test_op_pickle(name: str) -> None:
    op = make(OPS, name)
    assert objects_are_equal(
        send_to_process(op).apply(*op_inputs(name), rng=make_torch_generator(1)),
        op.apply(*op_inputs(name), rng=make_torch_generator(1)),
        equal_nan=True,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rng_device", [None, "cpu"])
@pytest.mark.parametrize("name", OPS)
def test_op_input_on_device(name: str, device: str, rng_device: str | None) -> None:
    rng = None if rng_device is None else make_torch_generator(1, device=rng_device)
    inputs = [value.to(device) for value in op_inputs(name)]
    assert make(OPS, name).apply(*inputs, rng=rng).device.type == device


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", OPS)
def test_op_rng_on_device(name: str, device: str) -> None:
    rng = make_torch_generator(1, device=device)
    assert make(OPS, name).apply(*op_inputs(name), rng=rng).device.type == "cpu"


# The parameters that can be passed by position: what to generate (parameters of a law, children,
# data). The bounds, the flags and the options are keyword-only.
POSITIONAL_PARAMETERS = {
    "compose.Map": ["op", "generators"],
    "compose.Choice": ["generators"],
    "compose.Merge": ["generators"],
    "compose.Periodic": ["generator", "period"],
    "compose.Transform": ["generator", "transformer"],
    "compose.Union": ["generators"],
    "compose.Vanilla": ["data"],
    "compose.VariableLength": ["generator", "seq_len"],
    "tensor.AsinhUniform": ["low", "high"],
    "tensor.Cauchy": ["loc", "scale"],
    "tensor.Exponential": ["rate"],
    "tensor.Eye": [],
    "core.Full": ["value"],
    "tensor.HalfCauchy": ["scale"],
    "tensor.HalfNormal": ["std"],
    "tensor.Integer": ["low", "high"],
    "tensor.LogNormal": ["mean", "std"],
    "tensor.LogUniform": ["low", "high"],
    "tensor.Multinomial": ["weights"],
    "tensor.Normal": ["mean", "std"],
    "tensor.Permutation": [],
    "tensor.Poisson": ["rate"],
    "tensor.Shaped": ["generator", "feature_size"],
    "tensor.Uniform": ["low", "high"],
    "sequence.Arange": [],
    "sequence.AutoRegressive": [],
    "sequence.Cat": ["generators", "changepoints"],
    "sequence.Constant": ["generator"],
    "sequence.Cumsum": ["generator"],
    "sequence.Markov": ["transition"],
    "sequence.Sort": ["generator"],
    "sequence.Wiener": ["std"],
    "example.tabular.BlobsClassification": ["centers"],
    "example.tabular.CirclesClassification": [],
    "example.tabular.Friedman1Regression": [],
    "example.tabular.Friedman2Regression": [],
    "example.tabular.Friedman3Regression": [],
    "example.tabular.HypercubeClassification": [],
    "example.tabular.LinearRegression": [],
    "example.tabular.MoonsClassification": [],
    "example.tabular.SparseUncorrelated": [],
    "example.tabular.SwissRoll": [],
    "example.tabular.make_uniform_blobs": [],
    "example.tabular.make_uniform_linear_regression": [],
    "op.Add": [],
    "op.Mul": [],
    "op.Sub": [],
    "op.Div": [],
    "op.Fmod": [],
    "op.Linear": [],
    "op.SineWave": [],
    "op.Cast": ["dtype"],
    "op.Clamp": [],
    "op.SampleExponential": [],
    "op.Logit": [],
    "op.Lut": ["weights"],
    "op.MaskSquare": ["num_mask"],
    "op.Normalize": [],
    "op.SamplePoisson": [],
    "op.Pow": ["exponent"],
    "op.Round": [],
    "op.Sequential": ["ops"],
    "op.Affine": ["in_size", "out_size"],
    "op.MLP": ["in_size", "hidden_size", "out_size"],
    "op.Argmax": [],
    "op.Threshold": ["threshold"],
    "op.Lookup": ["table"],
    "op.Abs": [],
    "op.Acosh": [],
    "op.Asinh": [],
    "op.Atanh": [],
    "op.Ceil": [],
    "op.Cos": [],
    "op.Cosh": [],
    "op.Exp": [],
    "op.Expm1": [],
    "op.Floor": [],
    "op.Frac": [],
    "op.Log": [],
    "op.Log1p": [],
    "op.Neg": [],
    "op.Rsqrt": [],
    "op.Sigmoid": [],
    "op.Sin": [],
    "op.Sinc": [],
    "op.Sinh": [],
    "op.Sqrt": [],
    "op.Tan": [],
    "op.Tanh": [],
    "transformer.Apply": ["op", "input_keys", "output_key"],
    "transformer.Remove": ["keys"],
    "transformer.Select": ["keys"],
    "transformer.Sequential": ["transformers"],
    "tensor.Bernoulli": ["prob"],
    "tensor.Binomial": ["num_trials", "prob"],
    "tensor.NegativeBinomial": ["num_successes", "prob"],
    "tensor.Beta": ["alpha", "beta"],
    "tensor.Gamma": ["concentration", "rate"],
    "tensor.StudentT": ["df", "loc", "scale"],
    "tensor.Laplace": ["loc", "scale"],
    "tensor.Weibull": ["concentration", "scale"],
    "tensor.Pareto": ["concentration", "scale"],
    "tensor.MultivariateNormal": ["mean", "covariance"],
    "tensor.Dirichlet": ["concentration"],
    "tensor.LowRank": ["factor"],
    "transformer.MissingValues": ["key", "rate"],
    "transformer.BlockMissing": ["key", "num_blocks", "length"],
    "transformer.Outliers": ["key", "rate", "scale"],
    "transformer.LabelNoise": ["key", "num_classes", "rate"],
    "transformer.AdditiveNoise": ["key", "generator"],
    "transformer.Quantize": ["key", "step"],
    "transformer.Drift": ["key", "generator"],
    "compose.Graph": ["nodes"],
    "compose.Node": ["parents", "op", "noise"],
    "example.tabular.Classification": [],
    "sequence.Arma": [],
    "example.task.Copy": [],
    "example.tabular.Survival": [],
    "sequence.PoissonProcess": [],
    "example.task.Parentheses": [],
    "example.tabular.SpiralsClassification": [],
    "sequence.Garch": [],
    "example.task.Reverse": [],
    "example.tabular.CheckerboardClassification": [],
    "sequence.OrnsteinUhlenbeck": [],
    "example.task.SortTask": [],
    "example.tabular.SCurve": [],
    "sequence.ColoredNoise": [],
    "example.task.Adding": [],
    "example.tabular.MultiLabel": [],
    "sequence.LogisticMap": [],
    "example.task.Arithmetic": [],
    "sequence.HawkesProcess": [],
    "example.tabular.Ranking": [],
    "example.timeseries.Lorenz": [],
    "example.task.NGram": [],
    "example.tabular.Interactions": [],
    "example.timeseries.VectorAutoRegressive": ["coefficients"],
    "example.task.KeyValueRecall": [],
    "example.tabular.Anomaly": [],
    "example.timeseries.ChangePoints": [],
}


@pytest.mark.parametrize("name", POSITIONAL_PARAMETERS)
def test_options_are_keyword_only(name: str) -> None:
    module_name, _, attribute = name.rpartition(".")
    obj = getattr(importlib.import_module(f"startorch.{module_name}"), attribute)
    positional = [
        parameter.name
        for parameter in inspect.signature(obj).parameters.values()
        if parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    ]
    assert positional == POSITIONAL_PARAMETERS[name]


def test_every_class_has_positional_parameters() -> None:
    cases = {
        *OPS,
        *TENSOR_GENERATORS,
        *EXAMPLE_GENERATORS,
        *EXAMPLE_TRANSFORMERS,
    }
    assert cases <= set(POSITIONAL_PARAMETERS)

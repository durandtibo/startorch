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
from typing import TYPE_CHECKING, Any

import pytest
import torch
from coola.equality import objects_are_equal
from coola.factory.config import OBJECT_TARGET
from coola.random import make_torch_generator
from coola.utils.tensor import is_cuda_available, is_mps_available

from startorch.core import Component, Generator, Transformer
from startorch.example import Node, make_uniform_blobs, make_uniform_linear_regression
from startorch.mechanism import Mechanism
from startorch.transformer import TensorTransformer

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

DEVICES = [
    pytest.param("cuda", marks=pytest.mark.skipif(not is_cuda_available(), reason="Requires CUDA")),
    pytest.param("mps", marks=pytest.mark.skipif(not is_mps_available(), reason="Requires MPS")),
]
# The cases that need an operation or a data type that torch does not support on MPS.
MPS_UNSUPPORTED = {"tensor.Integer", "tensor.Normal"}  # float64: integers and truncation
PACKAGES = [
    "core",
    "mechanism",
    "tensor",
    "sequence",
    "example",
    "transformer",
    "transformer.example",
]


def config(name: str, **kwargs: Any) -> dict:
    return {OBJECT_TARGET: f"startorch.{name}", **kwargs}


UNIFORM = config("tensor.Uniform")
FIELDS = config("example.Fields", generators={"value": UNIFORM, "time": UNIFORM})

TENSOR_GENERATORS = {
    "tensor.Vanilla": {"data": [[1.0] * 8] * 4},
    "tensor.SineWave": {"value": UNIFORM, "frequency": 1.0, "phase": 0.0, "amplitude": 2.0},
    "tensor.Linear": {"value": UNIFORM, "slope": 2.0, "intercept": 1.0},
    "tensor.Add": {"terms": [UNIFORM, 1.0]},
    "tensor.AsinhUniform": {"low": 1.0, "high": 2.0},
    "tensor.Cauchy": {},
    "tensor.Choice": {"generators": [0.0, 1.0]},
    "tensor.Div": {"left": UNIFORM, "right": 2.0},
    "tensor.Exponential": {},
    "tensor.Eye": {},
    "tensor.Fmod": {"left": UNIFORM, "right": 2.0},
    "core.Full": {"value": 1.0},
    "tensor.HalfCauchy": {},
    "tensor.HalfNormal": {},
    "tensor.Integer": {"low": 0, "high": 3},
    "tensor.LogNormal": {},
    "tensor.LogUniform": {"low": 1.0, "high": 2.0},
    "tensor.Mul": {"factors": [UNIFORM, 2.0]},
    "tensor.Multinomial": {"weights": [1.0, 2.0]},
    "tensor.Normal": {"min_value": -1.0, "max_value": 1.0},
    "tensor.Permutation": {},
    "tensor.Poisson": {},
    "tensor.Shaped": {"generator": UNIFORM, "feature_size": 2},
    "tensor.Sub": {"left": UNIFORM, "right": 2.0},
    "tensor.Transform": {"generator": UNIFORM, "transformer": config("transformer.Round")},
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
    "sequence.Periodic": {"generator": UNIFORM, "period": 2},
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
    "example.Node",
    parents=["z"],
    mechanism=config("mechanism.Linear", in_size=3, out_size=2),
    noise=UNIFORM,
)

EXAMPLE_GENERATORS = {
    "example.BlobsClassification": {"centers": [[0.0, 0.0], [1.0, 1.0]]},
    "example.Choice": {"generators": [FIELDS, FIELDS]},
    "example.CirclesClassification": {"noise_std": 0.1},
    "example.Fields": {"generators": {"value": UNIFORM}},
    "example.Friedman1Regression": {},
    "example.Friedman2Regression": {},
    "example.Friedman3Regression": {},
    "example.HypercubeClassification": {"num_classes": 2, "feature_size": 3},
    "example.LinearRegression": {"weights": [1.0, 2.0]},
    "example.Merge": {"generators": [FIELDS, FIELDS]},
    "example.MoonsClassification": {"noise_std": 0.1},
    "example.Periodic": {"generator": FIELDS, "period": 2},
    "example.SparseUncorrelated": {},
    "example.SwissRoll": {"hole": True},
    "example.Transform": {
        "generator": FIELDS,
        "transformer": config("transformer.example.Remove", keys=["missing"], missing_ok=True),
    },
    "example.Union": {"generators": [FIELDS]},
    "example.Vanilla": {"data": {"value": [[1.0] * 16] * 4}},
    "example.VariableLength": {"generator": FIELDS, "seq_len": 2},
    "example.DAG": {
        "nodes": {"z": config("tensor.Shaped", generator=UNIFORM, feature_size=3), "y": NODE}
    },
    "example.Classification": {},
    "example.Copy": {"min_length": 1},
    "example.Survival": {},
    "example.Parentheses": {},
    "example.SpiralsClassification": {},
    "example.Reverse": {},
    "example.CheckerboardClassification": {},
    "example.SortTask": {},
    "example.SCurve": {},
    "example.Adding": {},
    "example.MultiLabel": {},
    "example.Arithmetic": {},
    "example.Ranking": {},
    "example.Lorenz": {},
    "example.NGram": {},
    "example.Interactions": {},
    "example.VectorAutoRegressive": {"coefficients": [[0.5, 0.1], [0.0, 0.5]]},
    "example.KeyValueRecall": {"num_pairs": 2},
    "example.Anomaly": {},
    "example.ChangePoints": {},
}

TENSOR_TRANSFORMERS = {
    "transformer.Cast": {"dtype": "float32"},
    "transformer.Clamp": {"min_value": 0.0},
    "transformer.SampleExponential": {},
    "transformer.Logit": {},
    "transformer.Lut": {"weights": [1.0, 2.0]},
    "transformer.MaskSquare": {"num_mask": 1},
    "transformer.Normalize": {},
    "transformer.SamplePoisson": {},
    "transformer.Pow": {"exponent": 2.0},
    "transformer.Round": {},
    "transformer.Sequential": {"transformers": [config("transformer.Round")]},
    "transformer.Unary": {"op": "abs"},
}

EXAMPLE_TRANSFORMERS = {
    "transformer.example.Apply": {
        "transformer": config("transformer.Round"),
        "input_key": "a",
        "output_key": "c",
    },
    "transformer.example.Combine": {"op": "add", "input_keys": ["a", "b"], "output_key": "c"},
    "transformer.example.Remove": {"keys": ["a"]},
    "transformer.example.Select": {"keys": ["a"]},
    "transformer.example.Sequential": {
        "transformers": [config("transformer.example.Remove", keys=["missing"], missing_ok=True)]
    },
    "transformer.example.MissingValues": {"key": "a", "rate": 0.5},
    "transformer.example.BlockMissing": {"key": "a", "num_blocks": 1, "length": 2},
    "transformer.example.Outliers": {"key": "a", "rate": 0.5, "scale": 2.0},
    "transformer.example.LabelNoise": {"key": "a", "num_classes": 3, "rate": 0.5},
    "transformer.example.AdditiveNoise": {"key": "a", "generator": UNIFORM},
    "transformer.example.Quantize": {"key": "a", "step": 0.5},
    "transformer.example.Drift": {"key": "a", "generator": UNIFORM},
}

MECHANISMS = {
    "mechanism.Linear": {"in_size": 3, "out_size": 2},
    "mechanism.MLP": {"in_size": 3, "hidden_size": 4, "out_size": 2},
    "mechanism.Argmax": {},
    "mechanism.Threshold": {},
    "mechanism.Lookup": {"table": [[1.0, 2.0], [3.0, 4.0]]},
}

# The generators whose values are not of the default floating data type.
LONG_VALUES = {"tensor.Integer", "tensor.Multinomial", "sequence.Markov", "sequence.Arange"}


def make(cases: dict, name: str) -> Any:
    base = {
        id(MECHANISMS): Mechanism,
        id(TENSOR_GENERATORS): Generator,
        id(EXAMPLE_GENERATORS): Generator,
        id(TENSOR_TRANSFORMERS): TensorTransformer,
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


def tensor_input(name: str) -> torch.Tensor:
    if name == "transformer.Lut":
        return torch.tensor([[0, 1], [1, 0]])
    return torch.full((3, 3), 0.5)


def example_input(name: str) -> dict[str, torch.Tensor]:
    if name == "transformer.example.LabelNoise":
        return {"a": torch.tensor([0, 1]), "b": torch.tensor([1, 2])}
    if name in {"transformer.example.BlockMissing", "transformer.example.Drift"}:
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
        *MECHANISMS,
        *TENSOR_GENERATORS,
        *EXAMPLE_GENERATORS,
        *TENSOR_TRANSFORMERS,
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


@pytest.mark.parametrize("name", TENSOR_TRANSFORMERS)
def test_tensor_transformer_values(name: str) -> None:
    tensor = tensor_input(name)
    out = make(TENSOR_TRANSFORMERS, name).transform(tensor, rng=make_torch_generator(1))
    assert (out.shape, bool(out.isfinite().all())) == (tensor.shape, True)


@pytest.mark.parametrize("name", TENSOR_TRANSFORMERS)
def test_tensor_transformer_output_does_not_share_input(name: str) -> None:
    tensor = tensor_input(name)
    out = make(TENSOR_TRANSFORMERS, name).transform(tensor, rng=make_torch_generator(1))
    out.fill_(7)
    assert objects_are_equal(tensor, tensor_input(name))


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


@pytest.mark.parametrize("name", MECHANISMS)
def test_mechanism_to_config(name: str) -> None:
    mechanism = make(MECHANISMS, name)
    assert objects_are_equal(
        rebuild(mechanism).apply(mechanism_input(name)), mechanism.apply(mechanism_input(name))
    )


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


@pytest.mark.parametrize("name", TENSOR_TRANSFORMERS)
def test_tensor_transformer_to_config(name: str) -> None:
    transformer = make(TENSOR_TRANSFORMERS, name)
    assert objects_are_equal(
        rebuild(transformer).transform(tensor_input(name), rng=make_torch_generator(1)),
        transformer.transform(tensor_input(name), rng=make_torch_generator(1)),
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
#     Mechanisms               #
################################


def mechanism_input(name: str) -> torch.Tensor:
    if name == "mechanism.Lookup":
        return torch.tensor([[0], [1], [0], [1]])
    return torch.full((4, 3), 0.5)


@pytest.mark.parametrize("name", MECHANISMS)
def test_mechanism_values(name: str) -> None:
    out = make(MECHANISMS, name).apply(mechanism_input(name), rng=make_torch_generator(1))
    assert (out.ndim, out.shape[0], bool(out.isfinite().all())) == (2, 4, True)


@pytest.mark.parametrize("name", MECHANISMS)
def test_mechanism_does_not_change_input(name: str) -> None:
    inputs = mechanism_input(name)
    make(MECHANISMS, name).apply(inputs).fill_(7)
    assert objects_are_equal(inputs, mechanism_input(name))


@pytest.mark.parametrize("name", MECHANISMS)
def test_mechanism_pickle(name: str) -> None:
    mechanism = make(MECHANISMS, name)
    assert objects_are_equal(
        send_to_process(mechanism).apply(mechanism_input(name)),
        mechanism.apply(mechanism_input(name)),
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", MECHANISMS)
def test_mechanism_input_on_device(name: str, device: str) -> None:
    out = make(MECHANISMS, name).apply(mechanism_input(name).to(device))
    assert out.device.type == device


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


@pytest.mark.parametrize("name", TENSOR_TRANSFORMERS)
def test_tensor_transformer_pickle(name: str) -> None:
    transformer = make(TENSOR_TRANSFORMERS, name)
    restored = send_to_process(transformer)
    assert objects_are_equal(
        restored.transform(tensor_input(name), rng=make_torch_generator(1)),
        transformer.transform(tensor_input(name), rng=make_torch_generator(1)),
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
    [make_uniform_blobs, make_uniform_linear_regression],
)
def test_seeded_factory_default_device(factory: Callable) -> None:
    assert factory().generate((8,))["feature"].shape[0] == 8


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rng_device", [None, "cpu"])
@pytest.mark.parametrize("name", TENSOR_TRANSFORMERS)
def test_tensor_transformer_input_on_device(name: str, device: str, rng_device: str | None) -> None:
    rng = None if rng_device is None else make_torch_generator(1, device=rng_device)
    out = make(TENSOR_TRANSFORMERS, name).transform(tensor_input(name).to(device), rng=rng)
    assert out.device.type == device


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", TENSOR_TRANSFORMERS)
def test_tensor_transformer_rng_on_device(name: str, device: str) -> None:
    rng = make_torch_generator(1, device=device)
    out = make(TENSOR_TRANSFORMERS, name).transform(tensor_input(name), rng=rng)
    assert out.device.type == "cpu"


# The parameters that can be passed by position: what to generate (parameters of a law, children,
# data). The bounds, the flags and the options are keyword-only.
POSITIONAL_PARAMETERS = {
    "tensor.Add": ["terms"],
    "tensor.AsinhUniform": ["low", "high"],
    "tensor.Cauchy": ["loc", "scale"],
    "tensor.Choice": ["generators"],
    "tensor.Div": ["left", "right"],
    "tensor.Exponential": ["rate"],
    "tensor.Eye": [],
    "tensor.Fmod": ["left", "right"],
    "core.Full": ["value"],
    "tensor.HalfCauchy": ["scale"],
    "tensor.HalfNormal": ["std"],
    "tensor.Integer": ["low", "high"],
    "tensor.Linear": ["value", "slope", "intercept"],
    "tensor.LogNormal": ["mean", "std"],
    "tensor.LogUniform": ["low", "high"],
    "tensor.Mul": ["factors"],
    "tensor.Multinomial": ["weights"],
    "tensor.Normal": ["mean", "std"],
    "tensor.Permutation": [],
    "tensor.Poisson": ["rate"],
    "tensor.Shaped": ["generator", "feature_size"],
    "tensor.SineWave": ["value", "frequency", "phase", "amplitude"],
    "tensor.Sub": ["left", "right"],
    "tensor.Transform": ["generator", "transformer"],
    "tensor.Uniform": ["low", "high"],
    "tensor.Vanilla": ["data"],
    "sequence.Arange": [],
    "sequence.AutoRegressive": [],
    "sequence.Cat": ["generators", "changepoints"],
    "sequence.Constant": ["generator"],
    "sequence.Cumsum": ["generator"],
    "sequence.Markov": ["transition"],
    "sequence.Periodic": ["generator", "period"],
    "sequence.Sort": ["generator"],
    "sequence.Wiener": ["std"],
    "example.BlobsClassification": ["centers"],
    "example.Choice": ["generators"],
    "example.CirclesClassification": [],
    "example.Fields": ["generators"],
    "example.Friedman1Regression": [],
    "example.Friedman2Regression": [],
    "example.Friedman3Regression": [],
    "example.HypercubeClassification": [],
    "example.LinearRegression": [],
    "example.Merge": ["generators"],
    "example.MoonsClassification": [],
    "example.Periodic": ["generator", "period"],
    "example.SparseUncorrelated": [],
    "example.SwissRoll": [],
    "example.Transform": ["generator", "transformer"],
    "example.Union": ["generators"],
    "example.Vanilla": ["data"],
    "example.VariableLength": ["generator", "seq_len"],
    "example.make_uniform_blobs": [],
    "example.make_uniform_linear_regression": [],
    "transformer.Cast": ["dtype"],
    "transformer.Clamp": [],
    "transformer.Logit": [],
    "transformer.Lut": ["weights"],
    "transformer.MaskSquare": ["num_mask"],
    "transformer.Normalize": [],
    "transformer.Pow": ["exponent"],
    "transformer.Round": [],
    "transformer.SampleExponential": [],
    "transformer.SamplePoisson": [],
    "transformer.Sequential": ["transformers"],
    "transformer.Unary": ["op"],
    "transformer.example.Apply": ["transformer", "input_key", "output_key"],
    "transformer.example.Combine": ["op", "input_keys", "output_key"],
    "transformer.example.Remove": ["keys"],
    "transformer.example.Select": ["keys"],
    "transformer.example.Sequential": ["transformers"],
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
    "transformer.example.MissingValues": ["key", "rate"],
    "transformer.example.BlockMissing": ["key", "num_blocks", "length"],
    "transformer.example.Outliers": ["key", "rate", "scale"],
    "transformer.example.LabelNoise": ["key", "num_classes", "rate"],
    "transformer.example.AdditiveNoise": ["key", "generator"],
    "transformer.example.Quantize": ["key", "step"],
    "transformer.example.Drift": ["key", "generator"],
    "mechanism.Linear": ["in_size", "out_size"],
    "example.DAG": ["nodes"],
    "example.Node": ["parents", "mechanism", "noise"],
    "mechanism.MLP": ["in_size", "hidden_size", "out_size"],
    "mechanism.Argmax": [],
    "mechanism.Threshold": ["threshold"],
    "mechanism.Lookup": ["table"],
    "example.Classification": [],
    "sequence.Arma": [],
    "example.Copy": [],
    "example.Survival": [],
    "sequence.PoissonProcess": [],
    "example.Parentheses": [],
    "example.SpiralsClassification": [],
    "sequence.Garch": [],
    "example.Reverse": [],
    "example.CheckerboardClassification": [],
    "sequence.OrnsteinUhlenbeck": [],
    "example.SortTask": [],
    "example.SCurve": [],
    "sequence.ColoredNoise": [],
    "example.Adding": [],
    "example.MultiLabel": [],
    "sequence.LogisticMap": [],
    "example.Arithmetic": [],
    "sequence.HawkesProcess": [],
    "example.Ranking": [],
    "example.Lorenz": [],
    "example.NGram": [],
    "example.Interactions": [],
    "example.VectorAutoRegressive": ["coefficients"],
    "example.KeyValueRecall": [],
    "example.Anomaly": [],
    "example.ChangePoints": [],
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
        *MECHANISMS,
        *TENSOR_GENERATORS,
        *EXAMPLE_GENERATORS,
        *TENSOR_TRANSFORMERS,
        *EXAMPLE_TRANSFORMERS,
    }
    assert cases <= set(POSITIONAL_PARAMETERS)

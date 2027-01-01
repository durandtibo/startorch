r"""Contract tests of every public law, temporal expression and dataset.

A new class without a case fails ``test_every_class_has_a_case``. The
operations have their own contract tests in
``tests/unit/ops/test_contract.py``.
"""

from __future__ import annotations

import inspect
import json
import math
import pickle
from functools import partial
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator
from coola.utils.tensor import is_cuda_available, is_mps_available

from startorch import laws, temporal
from startorch.core import Expr, Model
from startorch.datasets import causal, events, graphs, sequence, tabular, timeseries

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

DEVICES = [
    pytest.param("cuda", marks=pytest.mark.skipif(not is_cuda_available(), reason="Requires CUDA")),
    pytest.param("mps", marks=pytest.mark.skipif(not is_mps_available(), reason="Requires MPS")),
]
LENGTH = 9
# The cases that draw float64 values, which MPS does not support.
MPS_UNSUPPORTED = {
    "Arithmetic",
    "BlobsClassification",
    "Copy",
    "GaussianProcess",
    "Hierarchical",
    "HypercubeClassification",
    "Integer",
    "Interactions",
    "Interleave",
    "KeyValueRecall",
    "NGram",
    "Parentheses",
    "Reverse",
    "SortTask",
    "Truncated",
    "VonMises",
    "Zipf",
    "ModularArithmetic",
    "Palindromes",
    "RegularGrammar",
    "StackOperations",
    "MultiHopRecall",
    "ErdosRenyi",
    "StochasticBlockModel",
}

LAWS: dict[str, Callable[[], Expr]] = {
    "AsinhUniform": partial(laws.AsinhUniform, -1.0, 1.0),
    "Bernoulli": laws.Bernoulli,
    "Beta": laws.Beta,
    "Binomial": partial(laws.Binomial, 3, 0.5),
    "Categorical": partial(laws.Categorical, [1.0, 2.0]),
    "Cauchy": laws.Cauchy,
    "Dirichlet": partial(laws.Dirichlet, [1.0, 2.0]),
    "Exponential": laws.Exponential,
    "Gamma": laws.Gamma,
    "HalfCauchy": laws.HalfCauchy,
    "HalfNormal": laws.HalfNormal,
    "Integer": partial(laws.Integer, 0, 3),
    "Laplace": laws.Laplace,
    "LogNormal": laws.LogNormal,
    "LogUniform": partial(laws.LogUniform, 1.0, 2.0),
    "Mixture": partial(laws.Mixture, [1.0, 2.0]),
    "MultivariateNormal": partial(laws.MultivariateNormal, [0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]]),
    "NegativeBinomial": partial(laws.NegativeBinomial, 3.0, 0.5),
    "Normal": laws.Normal,
    "Pareto": laws.Pareto,
    "Permutation": partial(laws.Permutation, 4),
    "Poisson": laws.Poisson,
    "StudentT": partial(laws.StudentT, 3.0),
    "Truncated": lambda: laws.Truncated(laws.Normal(), low=-1.0, high=1.0),
    "Uniform": laws.Uniform,
    "Weibull": laws.Weibull,
    "ZeroInflated": lambda: laws.ZeroInflated(laws.Poisson(2.0), 0.3),
    "VonMises": lambda: laws.VonMises(1.0, 2.0),
    "Zipf": lambda: laws.Zipf(2.0),
    "InverseGamma": lambda: laws.InverseGamma(3.0, 2.0),
    "GaussianCopula": lambda: laws.GaussianCopula([[1.0, 0.5], [0.5, 1.0]]),
    "GaussianProcess": laws.GaussianProcess,
}

TEMPORAL: dict[str, Callable[[], Expr]] = {
    "Arange": temporal.Arange,
    "Arma": partial(temporal.Arma, ar=[0.5], ma=[0.5]),
    "AutoRegressive": partial(temporal.AutoRegressive, [0.5]),
    "ColoredNoise": temporal.ColoredNoise,
    "Constant": partial(temporal.Constant, laws.Uniform()),
    "Garch": temporal.Garch,
    "HawkesProcess": temporal.HawkesProcess,
    "LogisticMap": temporal.LogisticMap,
    "Markov": partial(temporal.Markov, [[1.0, 1.0], [1.0, 1.0]]),
    "OrnsteinUhlenbeck": temporal.OrnsteinUhlenbeck,
    "Periodic": partial(temporal.Periodic, temporal.Arange(), 2),
    "PoissonProcess": temporal.PoissonProcess,
    "Scan": lambda: temporal.Scan({"x": 0.0}, {"x": temporal.prev("x") + 1.0}, output="x"),
    "SegmentIndex": partial(temporal.SegmentIndex, [2]),
    "Segments": partial(temporal.Segments, [1.0, 2.0], [2]),
    "Wiener": temporal.Wiener,
    "SDE": temporal.SDE,
}

TABULAR: dict[str, Callable[[], Model]] = {
    "Anomaly": partial(tabular.Anomaly, seed=1),
    "BlobsClassification": partial(tabular.BlobsClassification, [[0.0, 1.0]]),
    "CheckerboardClassification": tabular.CheckerboardClassification,
    "CirclesClassification": tabular.CirclesClassification,
    "Classification": partial(tabular.Classification, seed=1),
    "Friedman1Regression": tabular.Friedman1Regression,
    "Friedman2Regression": tabular.Friedman2Regression,
    "Friedman3Regression": tabular.Friedman3Regression,
    "HypercubeClassification": tabular.HypercubeClassification,
    "Interactions": partial(tabular.Interactions, seed=1),
    "LinearRegression": partial(tabular.LinearRegression, weights=[1.0, 2.0]),
    "MoonsClassification": tabular.MoonsClassification,
    "MultiLabel": partial(tabular.MultiLabel, seed=1),
    "Ranking": partial(tabular.Ranking, seed=1),
    "SCurve": tabular.SCurve,
    "SparseUncorrelated": tabular.SparseUncorrelated,
    "SpiralsClassification": tabular.SpiralsClassification,
    "Survival": partial(tabular.Survival, seed=1),
    "SwissRoll": tabular.SwissRoll,
    "MixedTable": partial(tabular.MixedTable, seed=1),
    "Hierarchical": partial(tabular.Hierarchical, seed=1),
}

GRAPHS: dict[str, Callable[[], Model]] = {
    "ErdosRenyi": partial(graphs.ErdosRenyi, min_nodes=2),
    "PreferentialAttachment": graphs.PreferentialAttachment,
    "StochasticBlockModel": partial(graphs.StochasticBlockModel, seed=1),
}

SERIES: dict[str, Callable[[], Model]] = {
    "Adding": sequence.Adding,
    "Arithmetic": sequence.Arithmetic,
    "Copy": sequence.Copy,
    "KeyValueRecall": sequence.KeyValueRecall,
    "NGram": partial(sequence.NGram, seed=1),
    "Parentheses": sequence.Parentheses,
    "Reverse": sequence.Reverse,
    "SortTask": sequence.SortTask,
    "ChangePoints": timeseries.ChangePoints,
    "Lorenz": timeseries.Lorenz,
    "VectorAutoRegressive": partial(timeseries.VectorAutoRegressive, [[0.5]]),
    "RegimeSwitching": partial(
        timeseries.RegimeSwitching, [[9.0, 1.0], [1.0, 9.0]], means=[0.0, 1.0], stds=[1.0, 2.0]
    ),
    "LinearGaussianStateSpace": partial(
        timeseries.LinearGaussianStateSpace, [[0.5]], [[1.0], [2.0]]
    ),
    "LotkaVolterra": timeseries.LotkaVolterra,
    "SIR": timeseries.SIR,
    "MackeyGlass": timeseries.MackeyGlass,
    "DoublePendulum": timeseries.DoublePendulum,
    "Queue": timeseries.Queue,
    "Inventory": timeseries.Inventory,
    "ModularArithmetic": sequence.ModularArithmetic,
    "InductionHeads": sequence.InductionHeads,
    "Palindromes": sequence.Palindromes,
    "RegularGrammar": partial(sequence.RegularGrammar, [[0, 1], [1, 0]], accepting=[0]),
    "ContextFreeGrammar": sequence.ContextFreeGrammar,
    "StackOperations": sequence.StackOperations,
    "MultiHopRecall": sequence.MultiHopRecall,
    "InContextRegression": sequence.InContextRegression,
}


def make_interleave() -> temporal.Interleave:
    events = {"time": temporal.PoissonProcess()}
    return temporal.Interleave([Model(events), Model(events)])


def make_model(factory: Callable[[], Expr]) -> Model:
    return Model({"x": factory()})


EVENTS: dict[str, Callable[[], Model]] = {
    "MarkedHawkes": partial(events.MarkedHawkes, [1.0, 0.5], [[0.2, 0.1], [0.0, 0.3]]),
    "CompetingRisks": partial(events.CompetingRisks, seed=1),
}


CAUSAL: dict[str, Callable[[], Model]] = {
    "TreatmentEffect": partial(causal.TreatmentEffect, seed=1),
    "InstrumentalVariable": causal.InstrumentalVariable,
    "BiasedClassification": partial(causal.BiasedClassification, seed=1),
}


CASES: dict[str, Callable[[], Model]] = (
    {name: partial(make_model, factory) for name, factory in (LAWS | TEMPORAL).items()}
    | TABULAR
    | SERIES
    | EVENTS
    | CAUSAL
    | GRAPHS
    | {"Interleave": make_interleave}
)


def length_of(model: Model) -> int | None:
    return LENGTH if any(var.time for var in model.schema.values()) else None


def sample(model: Model, num_examples: int = 4, **kwargs: object) -> dict[str, torch.Tensor]:
    return model.sample(num_examples, length=length_of(model), rng=1, **kwargs)


@pytest.fixture
def float64_default() -> Iterator[None]:
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


@pytest.mark.parametrize(
    ("module", "cases"),
    [
        (laws, LAWS),
        # ``Lags`` and ``Prev`` are only valid in the step of a recurrence
        (temporal, TEMPORAL | {"Interleave": None, "Lags": None, "Prev": None}),
        (tabular, TABULAR),
        (sequence, SERIES),
        (timeseries, SERIES),
        (events, EVENTS),
        (causal, CAUSAL),
        (graphs, GRAPHS),
    ],
)
def test_every_class_has_a_case(module: object, cases: dict) -> None:
    public = {
        name
        for name in module.__all__
        if inspect.isclass(getattr(module, name)) and not inspect.isabstract(getattr(module, name))
    }
    assert public - set(cases) == set()


@pytest.mark.parametrize("num_examples", [0, 4])
@pytest.mark.parametrize("name", CASES)
def test_matches_schema(name: str, num_examples: int) -> None:
    model = CASES[name]()
    batch = sample(model, num_examples)
    assert {key: value.shape for key, value in batch.items()} == {
        key: (num_examples, *([LENGTH] if var.time else []), *var.shape)
        for key, var in model.schema.items()
    }


@pytest.mark.parametrize("name", CASES)
def test_same_seed(name: str) -> None:
    model = CASES[name]()
    assert objects_are_equal(sample(model), sample(model), equal_nan=True)


@pytest.mark.parametrize("name", CASES)
def test_configuration(name: str) -> None:
    model = CASES[name]()
    resolved = type(model).resolve(json.loads(json.dumps(model.to_config(), allow_nan=False)))
    assert objects_are_equal(sample(resolved), sample(model), equal_nan=True)


@pytest.mark.parametrize("name", CASES)
def test_pickle(name: str) -> None:
    model = CASES[name]()
    loaded = pickle.loads(pickle.dumps(model))  # noqa: S301
    assert objects_are_equal(sample(loaded), sample(model), equal_nan=True)


@pytest.mark.parametrize("name", CASES)
def test_output_is_owned_by_caller(name: str) -> None:
    model = CASES[name]()
    expected = sample(model)
    for value in sample(model).values():
        value.zero_()
    assert objects_are_equal(sample(model), expected, equal_nan=True)


@pytest.mark.usefixtures("float64_default")
@pytest.mark.parametrize("name", CASES)
def test_default_dtype(name: str) -> None:
    batch = sample(CASES[name]())
    assert {value.dtype for value in batch.values() if value.is_floating_point()} <= {torch.float64}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CASES)
def test_device(name: str, device: str) -> None:
    if device == "mps" and name in MPS_UNSUPPORTED:
        pytest.skip("MPS does not support float64")
    model = CASES[name]()
    batch = model.sample(
        4, length=length_of(model), rng=make_torch_generator(1, device=device), device=device
    )
    assert {value.device.type for value in batch.values()} == {device}


@pytest.mark.parametrize(
    "factory",
    [
        partial(laws.Normal, mean=math.nan),
        partial(laws.Normal, std=math.nan),
        partial(laws.Uniform, math.nan, 1.0),
        partial(laws.Exponential, math.nan),
        partial(laws.Categorical, [math.nan]),
        partial(temporal.Wiener, math.nan),
        partial(temporal.Garch, omega=math.nan),
        partial(temporal.Arma, ar=[math.nan]),
        partial(tabular.SwissRoll, noise_std=math.nan),
        partial(timeseries.Lorenz, sigma=math.nan),
    ],
)
def test_nan_parameter_raises_at_construction(factory: Callable[[], object]) -> None:
    with pytest.raises(ValueError, match=r"nan|finite"):
        factory()


# the laws without a density
NO_DENSITY = {"Permutation"}


@pytest.mark.parametrize("name", sorted(set(LAWS) - NO_DENSITY - {"Mixture"}))
def test_log_prob_of_samples_is_finite(name: str) -> None:
    model = make_model(LAWS[name])
    assert torch.isfinite(model.log_prob(model.sample(64, length=length_of(model), rng=1))).all()


@pytest.mark.parametrize(
    "factory",
    [
        partial(tabular.LinearRegression, weights=[1.0, 2.0], noise_std=0.5),
        partial(tabular.Friedman1Regression, noise_std=0.5),
    ],
)
def test_log_prob_of_noisy_dataset(factory: Callable[[], Model]) -> None:
    model = factory()
    assert torch.isfinite(model.log_prob(model.sample(8, rng=1, keep="all"))).all()


@pytest.mark.parametrize("name", CASES)
def test_keep_all_keeps_the_outputs(name: str) -> None:
    model = CASES[name]()
    if not isinstance(model, Model):
        pytest.skip("Only a model has latent variables")
    batch = sample(model, keep="all")
    assert objects_are_equal(
        {key: batch[key] for key in model.schema}, sample(model), equal_nan=True
    )

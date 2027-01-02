r"""Contract tests of every public class.

The classes are found by walking the packages, so a new class without a
case fails ``test_every_class_has_a_case``. The operations have their own
contract tests in ``tests/unit/ops/test_contract.py``.
"""

from __future__ import annotations

import importlib
import inspect
import json
import math
import pickle
import pkgutil
from functools import partial
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.random import make_torch_generator
from coola.utils.tensor import is_cuda_available, is_mps_available

import startorch
from startorch import data, laws, ops, priors, processes
from startorch.core import (
    Apply,
    Component,
    Constant,
    Expr,
    FunctionOp,
    Model,
    Ref,
    Shared,
    Stream,
)
from startorch.core.expr import Context
from startorch.datasets import catalogue, sequence, tabular, timeseries
from startorch.laws import kernels

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

DEVICES = [
    pytest.param("cuda", marks=pytest.mark.skipif(not is_cuda_available(), reason="Requires CUDA")),
    pytest.param("mps", marks=pytest.mark.skipif(not is_mps_available(), reason="Requires MPS")),
]
LENGTH = 9
# The cases that draw float64 values, which MPS does not support.
MPS_UNSUPPORTED = {
    "contextual_bandit",
    "partially_observed_mdp",
    "matrix_game",
    "causal_queries",
    "irregular_series",
    "retail_demand",
    "graph_connectivity",
    "k_sat",
    "shortest_path",
    "SumKernel",
    "ProductKernel",
    "mediation",
    "staggered_adoption",
    "bandit",
    "grid_world",
    "random_mdp",
    "recommender_logs",
    "user_item_events",
    "arithmetic",
    "time_series_anomalies",
    "blobs_classification",
    "copy",
    "GaussianProcess",
    "hierarchical",
    "hypercube_classification",
    "Integer",
    "interactions",
    "Interleave",
    "key_value_recall",
    "state_tracking",
    "function_composition",
    "ngram",
    "parentheses",
    "reverse",
    "sort_task",
    "Truncated",
    "VonMises",
    "Zipf",
    "modular_arithmetic",
    "palindromes",
    "regular_grammar",
    "stack_operations",
    "multi_hop_recall",
    "erdos_renyi",
    "stochastic_block_model",
    "RBF",
    "Matern",
    "PeriodicKernel",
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
    "BetaPrime": partial(laws.BetaPrime, 2.0, 3.0),
    "ChiSquare": partial(laws.ChiSquare, 3.0),
    "Geometric": laws.Geometric,
    "EmpiricalCopula": partial(
        laws.EmpiricalCopula, [[0.0, 1.0], [2.0, 3.0]], [[1.0, 0.5], [0.5, 1.0]]
    ),
    "StickBreaking": partial(laws.StickBreaking, 4),
    "Mallows": partial(laws.Mallows, [2, 0, 1]),
    "PlackettLuce": partial(laws.PlackettLuce, [1.0, 2.0, 3.0]),
    "InverseWishart": partial(laws.InverseWishart, 4.0, [[1.0, 0.0], [0.0, 1.0]]),
    "MultivariateStudentT": partial(
        laws.MultivariateStudentT, 3.0, [0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]]
    ),
    "Triangular": laws.Triangular,
    "Wishart": partial(laws.Wishart, 4.0, [[1.0, 0.0], [0.0, 1.0]]),
    "ZeroInflated": lambda: laws.ZeroInflated(laws.Poisson(2.0), 0.3),
    "VonMises": lambda: laws.VonMises(1.0, 2.0),
    "Zipf": lambda: laws.Zipf(2.0),
    "AlphaStable": partial(laws.AlphaStable, 1.5, 0.5),
    "Empirical": partial(laws.Empirical, [[1.0, 2.0], [3.0, 4.0]]),
    "LKJCorrelation": partial(laws.LKJCorrelation, 3, 2.0),
    "BetaBinomial": partial(laws.BetaBinomial, 5, 2.0, 3.0),
    "Multinomial": partial(laws.Multinomial, 5, [1.0, 2.0, 1.0]),
    "SkewNormal": partial(laws.SkewNormal, skewness=3.0),
    "GeneralizedExtremeValue": partial(laws.GeneralizedExtremeValue, concentration=0.2),
    "Gumbel": laws.Gumbel,
    "Logistic": laws.Logistic,
    "InverseGamma": lambda: laws.InverseGamma(3.0, 2.0),
    "GaussianCopula": lambda: laws.GaussianCopula([[1.0, 0.5], [0.5, 1.0]]),
    "GaussianProcess": laws.GaussianProcess,
}

TEMPORAL: dict[str, Callable[[], Expr]] = {
    "Arange": processes.Arange,
    "Arma": partial(processes.Arma, ar=[0.5], ma=[0.5]),
    "AutoRegressive": partial(processes.AutoRegressive, [0.5]),
    "ColoredNoise": processes.ColoredNoise,
    "Hold": partial(processes.Hold, laws.Uniform()),
    "Garch": processes.Garch,
    "CoxIngersollRoss": processes.CoxIngersollRoss,
    "FractionalBrownianMotion": partial(processes.FractionalBrownianMotion, 0.7),
    "Heston": processes.Heston,
    "ODE": partial(processes.ODE, ops.Neg(), [1.0, 2.0]),
    "BirthDeathProcess": partial(processes.BirthDeathProcess, [1.0, 1.0], [2.0, 2.0]),
    "ContinuousTimeMarkov": partial(processes.ContinuousTimeMarkov, [[0.0, 1.0], [2.0, 0.0]]),
    "InhomogeneousPoissonProcess": partial(
        processes.InhomogeneousPoissonProcess, ops.Sigmoid(), max_rate=1.0
    ),
    "QueueNetwork": partial(processes.QueueNetwork, [1.0, 0.5], [2.0, 2.0]),
    "MertonJumpDiffusion": processes.MertonJumpDiffusion,
    "HawkesProcess": processes.HawkesProcess,
    "LogisticMap": processes.LogisticMap,
    "Markov": partial(processes.Markov, [[1.0, 1.0], [1.0, 1.0]]),
    "OrnsteinUhlenbeck": processes.OrnsteinUhlenbeck,
    "Periodic": partial(processes.Periodic, processes.Arange(), 2),
    "PoissonProcess": processes.PoissonProcess,
    "Scan": lambda: processes.Scan({"x": 0.0}, {"x": processes.prev("x") + 1.0}, output="x"),
    "SegmentIndex": partial(processes.SegmentIndex, [2]),
    "Segments": partial(processes.Segments, [1.0, 2.0], [2]),
    "Wiener": processes.Wiener,
    "SDE": processes.SDE,
}


def sizes_of(model: Model) -> dict[str, int] | None:
    return {axis: LENGTH for var in model.schema.values() for axis in var.axes} or None


KERNELS: dict[str, Callable[[], kernels.Kernel]] = {
    "RBF": kernels.RBF,
    "Matern": kernels.Matern,
    "PeriodicKernel": kernels.Periodic,
    "SumKernel": lambda: kernels.SumKernel(kernels.RBF(), kernels.Periodic()),
    "ProductKernel": lambda: kernels.ProductKernel(kernels.RBF(), kernels.Periodic()),
}


def make_gaussian_process(kernel: str) -> Model:
    return Model({"x": laws.GaussianProcess(KERNELS[kernel]())})


PRIORS: dict[str, Callable[[], priors.Prior]] = {
    "CausalGraphPrior": priors.CausalGraphPrior,
    "TimeSeriesPrior": priors.TimeSeriesPrior,
    "DecisionProcessPrior": priors.DecisionProcessPrior,
    "GaussianProcessPrior": priors.GaussianProcessPrior,
    "HierarchicalPanelPrior": priors.HierarchicalPanelPrior,
    "TabularPrior": priors.TabularPrior,
}

DATA: dict[str, Callable[[], Component]] = {
    "Dataset": partial(data.Dataset, tabular.swiss_roll(), num_examples=8, seed=1),
    "IterableDataset": partial(data.IterableDataset, tabular.swiss_roll(), batch_size=4, seed=1),
}


def make_interleave() -> processes.Interleave:
    events = {"time": processes.PoissonProcess()}
    return processes.Interleave([Model(events), Model(events)])


def make_model(factory: Callable[[], Expr]) -> Model:
    return Model({"x": factory()})


INFOS = catalogue()
DATASETS: dict[str, Callable[[], Model]] = {name: info.model for name, info in INFOS.items()}
# the other models of the datasets
VARIANTS: dict[str, Callable[[], Model]] = {
    f"in_context_function-{name}": partial(INFOS["in_context_function"].model, function_class=name)
    for name in ("sparse", "tree", "gp", "network")
}


SHARED: dict[str, Callable[[], Expr]] = {"Shared": partial(Shared, laws.Normal())}


CASES: dict[str, Callable[[], Model]] = (
    {name: partial(make_model, factory) for name, factory in (LAWS | TEMPORAL | SHARED).items()}
    | DATASETS
    | VARIANTS
    | {name: partial(make_gaussian_process, name) for name in KERNELS}
    | {"Interleave": make_interleave}
)

# The expressions that are only valid inside another object.
NESTED = {Apply, Ref, processes.Lags, processes.Position, processes.Prev}

# The cases that need a minimum number of steps.
NEEDS_STEPS = {
    "adding",
    "arithmetic",
    "copy",
    "key_value_recall",
    "function_composition",
    "state_tracking",
    "modular_arithmetic",
    "multi_hop_recall",
    "palindromes",
    "parentheses",
    "reverse",
    "SegmentIndex",
    "Segments",
    "sort_task",
}

# The cases that compute a recurrence from the noise of its steps only. The
# other recurrences read variables with a time axis, whose noise changes with
# the length.
RECURRENCES = [
    "partially_observed_mdp",
    "irregular_series",
    "Arma",
    "AutoRegressive",
    "double_pendulum",
    "Garch",
    "CoxIngersollRoss",
    "Heston",
    "BirthDeathProcess",
    "ContinuousTimeMarkov",
    "ODE",
    "MertonJumpDiffusion",
    "HawkesProcess",
    "LogisticMap",
    "lorenz",
    "lotka_volterra",
    "mackey_glass",
    "marked_hawkes",
    "Markov",
    "OrnsteinUhlenbeck",
    "regime_switching",
    "SDE",
    "sir",
    "Scan",
    "vector_auto_regressive",
]

# ``Interleave`` is not a model, so its variables cannot be changed.
MODELS = [name for name in CASES if name != "Interleave"]
TEMPORAL_CASES = [name for name in CASES if sizes_of(CASES[name]()) is not None]


def find_public_classes() -> set[type]:
    modules = [kernels] + [
        importlib.import_module(info.name)
        for info in pkgutil.walk_packages(startorch.__path__, "startorch.")
        if info.ispkg
    ]
    values = [
        getattr(module, name) for module in modules for name in getattr(module, "__all__", [])
    ]
    return {
        value
        for value in values
        if inspect.isclass(value) and issubclass(value, Component) and not inspect.isabstract(value)
    }


def sample(model: Model, num_examples: int = 4, **kwargs: object) -> dict[str, torch.Tensor]:
    return model.sample(num_examples, sizes=sizes_of(model), rng=1, **kwargs)


@pytest.fixture
def float64_default() -> Iterator[None]:
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


def test_every_class_has_a_case() -> None:
    factories = LAWS | TEMPORAL | DATASETS | PRIORS | DATA | SHARED
    covered = {type(factory()) for factory in [*factories.values(), *KERNELS.values()]}
    covered |= NESTED | {Component, Constant, FunctionOp, Model, processes.Interleave}
    covered |= {getattr(ops, name) for name in ops.__all__}
    assert find_public_classes() - covered == set()


@pytest.mark.parametrize("num_examples", [0, 4])
@pytest.mark.parametrize("name", CASES)
def test_matches_schema(name: str, num_examples: int) -> None:
    model = CASES[name]()
    batch = sample(model, num_examples)
    assert {key: value.shape for key, value in batch.items()} == {
        key: (*([] if var.shared else [num_examples]), *[LENGTH] * len(var.axes), *var.shape)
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
        4,
        sizes=sizes_of(model),
        rng=make_torch_generator(1, device=device),
        device=device,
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
        partial(processes.Wiener, math.nan),
        partial(processes.Garch, omega=math.nan),
        partial(processes.Arma, ar=[math.nan]),
        partial(tabular.swiss_roll, noise_std=math.nan),
        partial(timeseries.lorenz, sigma=math.nan),
    ],
)
def test_nan_parameter_raises_at_construction(factory: Callable[[], object]) -> None:
    with pytest.raises(ValueError, match=r"nan|finite"):
        factory()


# the laws without a density
NO_DENSITY = {"AlphaStable", "EmpiricalCopula", "Permutation"}


@pytest.mark.parametrize("name", sorted(set(LAWS) - NO_DENSITY - {"Mixture"}))
def test_log_prob_of_samples_is_finite(name: str) -> None:
    model = make_model(LAWS[name])
    assert torch.isfinite(model.log_prob(model.sample(64, sizes=sizes_of(model), rng=1))).all()


@pytest.mark.parametrize(
    "factory",
    [
        partial(tabular.linear_regression, weights=[1.0, 2.0], noise_std=0.5),
        partial(tabular.friedman1_regression, noise_std=0.5),
    ],
)
def test_log_prob_of_noisy_dataset(factory: Callable[[], Model]) -> None:
    model = factory()
    assert torch.isfinite(model.log_prob(model.sample(8, rng=1, keep="all"))).all()


# the cases whose samples have no density, and why. The ones of the datasets are in their
# description.
NO_LOG_PROB = {
    "AlphaStable": "the law has no density",
    "Arma": "warmup steps that are not observed",
    "AutoRegressive": "warmup steps that are not observed",
    "ColoredNoise": "a variable is not a law",
    "CoxIngersollRoss": "Clamp cannot be inverted",
    "EmpiricalCopula": "the law has no density",
    "Garch": "a latent initial state",
    "HawkesProcess": "a part of it is used elsewhere",
    "Heston": "a part of it is used elsewhere",
    "Hold": "a variable is not a law",
    "InhomogeneousPoissonProcess": "a variable is not a law",
    "LogisticMap": "a latent initial state",
    "MertonJumpDiffusion": "an operation has 2 random inputs",
    "Mixture": "a component is not a law",
    "Permutation": "the law has no density",
    "QueueNetwork": "a variable is not a law",
} | {
    name: ", ".join(info.metadata.no_density.values())
    for name, info in INFOS.items()
    if info.metadata.no_density
}
# the cases that need more than ``LENGTH`` steps
MIN_LENGTH = {"arithmetic": 6, "key_value_recall": 9, "multi_hop_recall": 9, "state_tracking": 9}


@pytest.mark.parametrize("length", [LENGTH, LENGTH + 4])
@pytest.mark.parametrize(
    "name",
    [name for name in CASES if name not in NO_LOG_PROB and name != "Interleave"],
)
def test_log_prob_of_tasks_is_finite(name: str, length: int) -> None:
    model = CASES[name]()
    sizes = {axis: max(length, MIN_LENGTH.get(name, 0)) for axis in sizes_of(model) or {}}
    batch = model.sample(3, sizes=sizes or None, rng=1, tasks=2, keep="all")
    density = model.log_prob(batch)
    assert density.shape[0] == 2
    assert torch.isfinite(density).all()


@pytest.mark.parametrize("name", sorted(NO_LOG_PROB))
def test_log_prob_of_exception_raises(name: str) -> None:
    model = CASES[name]()
    batch = sample(model, keep="all")
    with pytest.raises(NotImplementedError, match=r"density|inverted"):
        model.log_prob(batch)


@pytest.mark.parametrize("name", CASES)
def test_keep_all_keeps_the_outputs(name: str) -> None:
    model = CASES[name]()
    if not isinstance(model, Model):
        pytest.skip("Only a model has latent variables")
    batch = sample(model, keep="all")
    assert objects_are_equal(
        {key: batch[key] for key in model.schema}, sample(model), equal_nan=True
    )


@pytest.mark.parametrize("name", CASES)
def test_built_on_meta_device(name: str) -> None:
    with torch.device("meta"):
        model = CASES[name]()
    assert objects_are_equal(
        sample(model, device="cpu"), sample(CASES[name](), device="cpu"), equal_nan=True
    )


@pytest.mark.parametrize("name", sorted(set(TEMPORAL_CASES) - NEEDS_STEPS))
def test_length_0(name: str) -> None:
    model = CASES[name]()
    batch = model.sample(3, sizes=dict.fromkeys(model.axes, 0), rng=1)
    assert {key: value.shape for key, value in batch.items() if key in model.schema} == {
        key: (3, *[0] * len(var.axes), *var.shape) for key, var in model.schema.items()
    }


@pytest.mark.parametrize("name", sorted(NEEDS_STEPS))
def test_length_0_of_case_that_needs_steps(name: str) -> None:
    with pytest.raises(ValueError, match=r"`length` has to be at least|change points"):
        CASES[name]().sample(3, sizes={"time": 0}, rng=1)


@pytest.mark.parametrize("name", MODELS)
def test_sibling_keeps_the_values(name: str) -> None:
    model = CASES[name]()
    batch = sample(model.update(sibling=laws.Normal()))
    assert objects_are_equal(
        {key: batch[key] for key in model.schema}, sample(model), equal_nan=True
    )


@pytest.mark.parametrize("name", MODELS)
def test_intervention_keeps_the_other_values(name: str) -> None:
    model = CASES[name]()
    batch = sample(model.update(sibling=laws.Normal()).do(sibling=1.0))
    assert objects_are_equal(
        {key: batch[key] for key in model.schema}, sample(model), equal_nan=True
    )


@pytest.mark.parametrize("name", RECURRENCES)
def test_recurrence_is_causal(name: str) -> None:
    model = CASES[name]()
    short = model.sample(3, sizes={"time": 20}, rng=1)
    long = model.sample(3, sizes={"time": 40}, rng=1)
    # the noise of the later steps changes no earlier value, beyond rounding
    assert objects_are_allclose(
        {key: long[key][:, :20] if var.axes else long[key] for key, var in model.schema.items()},
        short,
        atol=1e-5,
        rtol=1e-4,
    )


def test_every_recurrence_is_checked_for_causality() -> None:
    recurrences = (processes.Markov, processes.Process, processes.Scan)
    found = {name for name, factory in TEMPORAL.items() if isinstance(factory(), recurrences)}
    assert found - set(RECURRENCES) == set()


@pytest.mark.parametrize("name", PRIORS)
def test_prior_same_seed(name: str) -> None:
    prior = PRIORS[name]()
    assert repr(prior.sample(seed=3)) == repr(prior.sample(seed=3))


@pytest.mark.parametrize("name", PRIORS)
def test_prior_configuration(name: str) -> None:
    prior = PRIORS[name]()
    config = json.loads(json.dumps(prior.to_config(), allow_nan=False))
    assert repr(type(prior).resolve(config).sample(seed=3)) == repr(prior.sample(seed=3))


@pytest.mark.parametrize("name", PRIORS)
def test_prior_built_on_meta_device(name: str) -> None:
    with torch.device("meta"):
        prior = PRIORS[name]()
    assert repr(prior.sample(seed=3)) == repr(PRIORS[name]().sample(seed=3))


def first_batch(dataset: data.Dataset | data.IterableDataset) -> dict[str, torch.Tensor]:
    if isinstance(dataset, data.Dataset):
        return dataset.generate(range(4))
    return dataset.generate_batch(0)


@pytest.mark.parametrize("name", DATA)
def test_data_configuration(name: str) -> None:
    dataset = DATA[name]()
    config = json.loads(json.dumps(dataset.to_config(), allow_nan=False))
    assert objects_are_equal(first_batch(type(dataset).resolve(config)), first_batch(dataset))


@pytest.mark.parametrize("name", DATA)
def test_data_built_on_meta_device(name: str) -> None:
    with torch.device("meta"):
        dataset = DATA[name]()
    assert objects_are_equal(first_batch(dataset), first_batch(DATA[name]()))


# values outside the support of each law
OUTSIDE_SUPPORT = (
    [
        (name, value)
        for name in (
            "Bernoulli",
            "Beta",
            "Binomial",
            "Categorical",
            "Dirichlet",
            "Integer",
            "Uniform",
        )
        for value in (-7, 1000)
    ]
    + [
        (name, -7)
        for name in ("BetaPrime", "ChiSquare", "Exponential", "Geometric", "Poisson", "Triangular")
    ]
    + [(name, -7) for name in ("InverseWishart", "Mallows", "PlackettLuce", "Wishart")]
)


@pytest.mark.parametrize(("name", "value"), OUTSIDE_SUPPORT)
def test_log_prob_outside_support(name: str, value: int) -> None:
    model = make_model(LAWS[name])
    sampled = model.sample(2, rng=1)["x"]
    assert torch.all(model.log_prob({"x": torch.full_like(sampled, value)}) == -torch.inf)


# the outputs that are class labels, groups or identifiers, and their number
LABELS = {
    "blobs_classification": {"target": 1},
    "checkerboard_classification": {"target": 2},
    "hypercube_classification": {"target": 50},
    "ranking": {"target": 5},
    "hierarchical": {"group": 10},
    "interactions": {"user": 1000, "item": 500},
    "stochastic_block_model": {"target": 4},
}


@pytest.mark.parametrize("name", LABELS)
def test_labels_have_categories(name: str) -> None:
    schema = CASES[name]().schema
    assert {key: schema[key].categories for key in LABELS[name]} == LABELS[name]


@pytest.mark.parametrize("name", CASES)
def test_dtype_and_categories_match_schema(name: str) -> None:
    model = CASES[name]()
    batch = sample(model, 64)
    dtypes = {"float": torch.float32, "int": torch.int64, "bool": torch.bool}
    assert [
        key
        for key, var in model.schema.items()
        if batch[key].dtype != dtypes[var.kind]
        or (
            var.categories is not None
            and not ((batch[key] >= 0) & (batch[key] < var.categories)).all()
        )
    ] == []


# The cases whose matrix products can differ by rounding with the number of examples.
MATRIX_PRODUCTS = {"GaussianProcess", "Matern", "PeriodicKernel", "RBF"}


def sample_index(model: Model, index: range) -> dict[str, torch.Tensor]:
    return model.sample(index=index, sizes=sizes_of(model), rng=1)


# a shared value has no dimension of examples
@pytest.mark.parametrize("name", sorted(set(CASES) - set(SHARED)))
def test_index_is_a_slice(name: str) -> None:
    model = CASES[name]()
    expected = {key: value[3:7] for key, value in sample(model, 7).items()}
    atol = 1e-5 if name in MATRIX_PRODUCTS else 0.0
    assert objects_are_allclose(
        sample_index(model, range(3, 7)), expected, rtol=0.0, atol=atol, equal_nan=True
    )


# the parameters of the reparameterized laws to differentiate (AlphaStable has no density), at values where the
# samples and the densities are smooth
GRADIENTS: list[tuple[type, dict[str, list]]] = [
    (laws.AlphaStable, {"alpha": [1.5], "skewness": [0.2], "loc": [0.5], "scale": [2.0]}),
    (laws.AsinhUniform, {"low": [-1.0], "high": [2.0]}),
    (laws.Cauchy, {"loc": [0.5], "scale": [2.0]}),
    (laws.Exponential, {"rate": [2.0]}),
    (laws.GeneralizedExtremeValue, {"loc": [0.5], "scale": [2.0], "concentration": [0.2]}),
    (laws.Gumbel, {"loc": [0.5], "scale": [2.0]}),
    (laws.HalfCauchy, {"scale": [2.0]}),
    (laws.HalfNormal, {"std": [2.0]}),
    (laws.Laplace, {"loc": [0.5], "scale": [2.0]}),
    (laws.LogNormal, {"mean": [0.5], "std": [2.0]}),
    (laws.LogUniform, {"low": [1.0], "high": [3.0]}),
    (laws.Logistic, {"loc": [0.5], "scale": [2.0]}),
    (laws.MultivariateNormal, {"mean": [0.5, 1.0], "covariance": [[1.0, 0.3], [0.3, 2.0]]}),
    (laws.Normal, {"mean": [0.5], "std": [2.0]}),
    (laws.Pareto, {"concentration": [2.0], "scale": [1.5]}),
    (laws.SkewNormal, {"loc": [0.5], "scale": [2.0], "skewness": [1.0]}),
    (laws.Uniform, {"low": [-1.0], "high": [2.0]}),
    (laws.Weibull, {"concentration": [2.0], "scale": [1.5]}),
    (laws.Triangular, {"low": [-1.0], "high": [2.0], "mode": [0.5]}),
]


def total_sample(law: type, parameters: dict[str, torch.Tensor]) -> torch.Tensor:
    return Model({"x": law(**parameters)}).sample(3, rng=1)["x"].sum()


def total_log_prob(
    law: type, parameters: dict[str, torch.Tensor], value: torch.Tensor
) -> torch.Tensor:
    return Model({"x": law(**parameters)}).log_prob({"x": value}).sum()


def finite_differences(
    total: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    parameters: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    r"""Compute the derivative of a sum with respect to the first
    element of each parameter."""
    step, output = 1e-6, {}
    for name, value in parameters.items():
        shift = torch.zeros_like(value)
        shift.view(-1)[0] = step
        above = total({**parameters, name: value + shift})
        below = total({**parameters, name: value - shift})
        output[name] = (above - below) / (2 * step)
    return output


def first_gradients(
    total: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    parameters: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    r"""Compute the gradient of a sum with respect to the first element of
    each parameter."""
    leaves = {name: value.clone().requires_grad_() for name, value in parameters.items()}
    gradients = torch.autograd.grad(total(leaves), list(leaves.values()), allow_unused=True)
    return {
        name: torch.zeros(()) + (0.0 if gradient is None else gradient.view(-1)[0])
        for name, gradient in zip(leaves, gradients, strict=True)
    }


def symmetric(parameters: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    r"""Only change the diagonal of a covariance, so it stays symmetric."""
    return {name: value for name, value in parameters.items() if name != "covariance"}


@pytest.mark.usefixtures("float64_default")
@pytest.mark.parametrize(("law", "values"), GRADIENTS)
def test_gradient_of_samples(law: type, values: dict[str, list]) -> None:
    parameters = {name: torch.tensor(value) for name, value in values.items()}
    total = partial(total_sample, law)
    assert objects_are_allclose(
        symmetric(first_gradients(total, parameters)),
        symmetric(finite_differences(total, parameters)),
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.usefixtures("float64_default")
@pytest.mark.parametrize(
    ("law", "values"), [case for case in GRADIENTS if case[0] is not laws.AlphaStable]
)
def test_gradient_of_log_prob(law: type, values: dict[str, list]) -> None:
    parameters = {name: torch.tensor(value) for name, value in values.items()}
    value = Model({"x": law(**parameters)}).sample(3, rng=1)["x"]
    total = partial(total_log_prob, law, value=value)
    assert objects_are_allclose(
        symmetric(first_gradients(total, parameters)),
        symmetric(finite_differences(total, parameters)),
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.parametrize("name", MODELS)
def test_first_task_is_the_default(name: str) -> None:
    model = CASES[name]()
    batch = sample(model, tasks=2)
    assert objects_are_equal(
        {key: value[0] for key, value in batch.items()}, sample(model), equal_nan=True
    )


@pytest.mark.parametrize("name", MODELS)
def test_range_of_tasks_is_a_slice(name: str) -> None:
    model = CASES[name]()
    batch = sample(model, tasks=3)
    assert objects_are_equal(
        {key: value[1:] for key, value in batch.items()},
        sample(model, tasks=range(1, 3)),
        equal_nan=True,
    )


# the datasets of all the domains
ALL_DATASETS = DATASETS | VARIANTS


@pytest.mark.parametrize("name", sorted(ALL_DATASETS))
def test_dataset_outputs_have_a_role(name: str) -> None:
    model = ALL_DATASETS[name]()
    assert [key for key, var in model.schema.items() if var.role is None] == []


@pytest.mark.parametrize(
    "factory",
    [
        partial(sequence.copy, min_length=2),
        partial(sequence.arithmetic, min_digits=2),
        partial(sequence.parentheses, min_pairs=2),
        sequence.context_free_grammar,
    ],
)
def test_dataset_mask_has_a_role(factory: Callable[[], Model]) -> None:
    assert factory().schema["time_mask"].role == "input"


@pytest.mark.parametrize("name", DATASETS)
def test_dataset_is_described(name: str) -> None:
    info = INFOS[name]
    model = info.model()
    assert info.metadata.budget_ms is not None
    info.sizes(model)  # raises if an axis has no default size
    assert set(info.metadata.no_density) <= set(model.graph.schema)


# the laws that cannot draw the steps of a loop at once
NOT_BATCHED_STEPS = {"GaussianProcess", "Mixture", "NegativeBinomial"}


@pytest.mark.parametrize("name", sorted(set(LAWS) - NOT_BATCHED_STEPS))
def test_law_draws_steps_as_a_loop(name: str) -> None:
    law = LAWS[name]()
    plan = Model({"x": law}).graph.plan
    node = plan.nodes[-1]
    context = Context(3, torch.device("cpu"), Stream(1))
    values = {
        key: plan.nodes[i].expr.compute({}, {}, context=context, stream=Stream(2))
        for key, i in node.inputs.items()
    }
    variables = {key: plan.nodes[i].var for key, i in node.inputs.items()}
    loop = Context(3, torch.device("cpu"), Stream(1), loop={})
    steps = [law.compute(values, variables, context=loop, stream=Stream(3)) for _ in range(40)]
    drawn = law.draw_steps(values, variables, 40, context=loop, stream=Stream(3))
    assert torch.equal(drawn, torch.stack(steps, dim=1))

r"""Contract tests of every law."""

from __future__ import annotations

import inspect

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import laws
from startorch.core import Expr, Law, Model
from startorch.core.keys import Keys

ONES = torch.ones(3)

LAWS: list[Expr] = [
    laws.AsinhUniform(-10.0, 10.0),
    laws.Bernoulli(0.3),
    laws.Beta(2.0, 3.0),
    laws.Binomial(5, 0.4),
    laws.Categorical(ONES),
    laws.Cauchy(),
    laws.Dirichlet(ONES),
    laws.Exponential(2.0),
    laws.Gamma(2.0, 3.0),
    laws.HalfCauchy(),
    laws.HalfNormal(),
    laws.Integer(2, 7),
    laws.Laplace(),
    laws.LogNormal(),
    laws.LogUniform(1.0, 2.0),
    laws.Mixture([0.0, 1.0]),
    laws.MultivariateNormal(torch.zeros(3), torch.eye(3)),
    laws.NegativeBinomial(3.0),
    laws.Normal(),
    laws.Pareto(3.0),
    laws.Permutation(3),
    laws.Poisson(2.0),
    laws.StudentT(3.0),
    laws.Truncated(laws.Normal(), 1.0, 2.0),
    laws.Uniform(),
    laws.Weibull(2.0),
    laws.ZeroInflated(laws.Poisson(2.0), 0.3),
    laws.VonMises(1.0, 2.0),
    laws.Zipf(2.0),
    laws.InverseGamma(3.0, 2.0),
    laws.GaussianCopula(torch.eye(3)),
    laws.GaussianProcess(),
    laws.Logistic(),
    laws.Gumbel(),
    laws.GeneralizedExtremeValue(concentration=0.2),
    laws.SkewNormal(skewness=2.0),
    laws.Multinomial(5, ONES),
    laws.BetaBinomial(5, 2.0, 3.0),
    laws.LKJCorrelation(3),
    laws.Empirical(torch.eye(3)),
    laws.AlphaStable(1.5),
    laws.BetaPrime(2.0, 3.0),
    laws.ChiSquare(3.0),
    laws.Geometric(0.3),
    laws.InverseWishart(4.0, torch.eye(3)),
    laws.MultivariateStudentT(3.0, torch.zeros(3), torch.eye(3)),
    laws.Triangular(),
    laws.Wishart(4.0, torch.eye(3)),
    laws.PlackettLuce(ONES),
    laws.StickBreaking(3),
    laws.EmpiricalCopula(torch.eye(3), torch.eye(3)),
    laws.Mallows([2, 0, 1]),
]


def ids(law: Expr) -> str:
    return type(law).__name__


def test_every_law_has_a_case() -> None:
    public = {name for name in laws.__all__ if inspect.isclass(getattr(laws, name))}
    assert {type(law).__name__ for law in LAWS} == public


def sizes_of(law: Expr) -> dict[str, int] | None:
    return {"time": 4} if Model({"x": law}).schema["x"].axes else None


@pytest.mark.parametrize("num_examples", [0, 1, 5])
@pytest.mark.parametrize("law", LAWS, ids=ids)
def test_law_matches_schema(law: Expr, num_examples: int) -> None:
    var = Model({"x": law}).schema["x"]
    steps = (4,) if var.axes else ()
    assert law.sample(num_examples, sizes=sizes_of(law), rng=1).shape == (
        num_examples,
        *steps,
        *var.shape,
    )


@pytest.mark.parametrize("law", LAWS, ids=ids)
def test_law_default_dtype(law: Expr) -> None:
    kind = Model({"x": law}).schema["x"].kind
    expected = {"float": torch.float32, "int": torch.int64}[kind]
    assert law.sample(2, sizes=sizes_of(law), rng=1).dtype == expected


@pytest.mark.parametrize("law", LAWS, ids=ids)
def test_law_same_seed(law: Expr) -> None:
    sizes = sizes_of(law)
    assert objects_are_equal(law.sample(5, sizes=sizes, rng=1), law.sample(5, sizes=sizes, rng=1))


@pytest.mark.parametrize("law", LAWS, ids=ids)
def test_law_configuration(law: Expr) -> None:
    resolved = type(law).resolve(law.to_config())
    sizes = sizes_of(law)
    assert objects_are_equal(
        resolved.sample(3, sizes=sizes, rng=1),
        law.sample(3, sizes=sizes, rng=1),
    )


@pytest.mark.parametrize(
    "law", [law for law in LAWS if isinstance(law, Law) and not law.reparameterized], ids=ids
)
def test_rejection_law_has_no_noise(law: Law) -> None:
    with pytest.raises(NotImplementedError, match=r"has no noise"):
        law.noise((1,), keys=Keys((1, 2), torch.arange(1)))


# ``Truncated``, ``Mixture`` and ``ZeroInflated`` take their axes from their inputs
TEMPORAL = [
    type(law).resolve({**law.to_config(), "axes": "time"})
    for law in LAWS
    if "axes" in law.to_config()
]


@pytest.mark.parametrize("size", [(0, 3), (2, 0), (2, 3)])
@pytest.mark.parametrize("law", TEMPORAL, ids=ids)
def test_law_time(law: Law, size: tuple[int, int]) -> None:
    var = Model({"x": law}).schema["x"]
    assert law.sample(size[0], sizes={"time": size[1]}, rng=1).shape == (*size, *var.shape)

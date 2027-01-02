r"""Compare the densities of the recurrences with their closed forms and
with the same models written with one variable per step."""

from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch import Model, laws, ops, processes
from startorch.core import Expr, Ref
from startorch.datasets import timeseries

LENGTH = 6


def normal(mean: torch.Tensor | float, std: float = 1.0) -> torch.distributions.Normal:
    return torch.distributions.Normal(mean, std, validate_args=False)


def sample(expr: Expr, **sizes: object) -> tuple[Model, dict[str, torch.Tensor]]:
    model = Model({"x": expr})
    sizes = {"time": LENGTH, **sizes}
    return model, model.sample(4, rng=1, sizes=sizes)


def test_autoregressive() -> None:
    model, batch = sample(processes.AutoRegressive([0.5, -0.2], warmup=0))
    value = batch["x"]
    past = torch.cat([torch.zeros(4, 2), value], dim=1)
    mean = 0.5 * past[:, 1:-1] - 0.2 * past[:, :-2]
    assert objects_are_allclose(model.log_prob(batch), normal(mean).log_prob(value).sum(1))


def test_arma() -> None:
    model, batch = sample(processes.Arma(ar=[0.5], ma=[0.3], warmup=0))
    value = batch["x"]
    previous, noise, expected = torch.zeros(4), torch.zeros(4), torch.zeros(4)
    for t in range(LENGTH):
        mean = 0.5 * previous + 0.3 * noise
        expected = expected + normal(mean).log_prob(value[:, t])
        previous, noise = value[:, t], value[:, t] - mean
    assert objects_are_allclose(model.log_prob(batch), expected)


def test_random_walk() -> None:
    model, batch = sample(processes.Wiener(2.0))
    increments = batch["x"].diff(dim=1)
    assert objects_are_allclose(model.log_prob(batch), normal(0.0, 2.0).log_prob(increments).sum(1))


def test_random_walk_not_starting_at_zero() -> None:
    model, batch = sample(processes.Wiener())
    assert (model.log_prob({"x": batch["x"] + 1.0}) == -torch.inf).all()


def test_markov_chain() -> None:
    transition = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
    model, batch = sample(processes.Markov(transition, init=[3.0, 1.0]))
    states = batch["x"]
    expected = torch.tensor([0.75, 0.25])[states[:, 0]].log()
    expected = expected + transition[states[:, :-1], states[:, 1:]].log().sum(1)
    assert objects_are_allclose(model.log_prob(batch), expected)


def test_ornstein_uhlenbeck_stationary_start() -> None:
    model, batch = sample(processes.OrnsteinUhlenbeck(mean=1.0, theta=2.0, sigma=2.0), time=1)
    # the stationary standard deviation is sigma / sqrt(2 theta) = 1
    assert objects_are_allclose(model.log_prob(batch), normal(1.0).log_prob(batch["x"][:, 0]))


def test_poisson_process() -> None:
    model, batch = sample(processes.PoissonProcess(rate=2.0))
    gaps = batch["x"].diff(dim=1, prepend=torch.zeros(4, 1))
    expected = torch.distributions.Exponential(2.0).log_prob(gaps).sum(1)
    assert objects_are_allclose(model.log_prob(batch), expected)


def test_cumulative_sum() -> None:
    model, batch = sample(ops.Cumsum()(laws.Normal(axes="time")))
    increments = batch["x"].diff(dim=1, prepend=torch.zeros(4, 1))
    assert objects_are_allclose(model.log_prob(batch), normal(0.0).log_prob(increments).sum(1))


def test_one_variable_per_step() -> None:
    scan = processes.Scan(
        init={"x": 1.0},
        step={"x": 0.5 * processes.prev("x") + laws.Normal(std=2.0)},
        output="x",
    )
    model, batch = sample(scan, time=3)
    unrolled = Model(
        {
            "x0": laws.Normal(mean=0.5, std=2.0),
            "x1": laws.Normal(mean=0.5 * Ref("x0"), std=2.0),
            "x2": laws.Normal(mean=0.5 * Ref("x1"), std=2.0),
        }
    )
    values = {f"x{t}": batch["x"][:, t] for t in range(3)}
    assert objects_are_allclose(model.log_prob(batch), unrolled.log_prob(values))


@pytest.mark.parametrize(
    "process",
    [
        processes.AutoRegressive([0.5], warmup=0),
        processes.Arma(ar=[0.5], ma=[0.3], warmup=0),
        processes.Wiener(),
        processes.OrnsteinUhlenbeck(),
        processes.Markov([[0.9, 0.1], [0.2, 0.8]]),
        processes.PoissonProcess(),
    ],
)
def test_padded_steps_are_ignored(process: Expr) -> None:
    model, batch = sample(process, time=(1, LENGTH))
    first = {"x": batch["x"][:1]}
    length = int(batch["time_mask"][0].sum())
    expected = model.log_prob({"x": first["x"][:, :length]})
    assert objects_are_allclose(model.log_prob(batch)[:1], expected)


def test_regime_switching() -> None:
    model = timeseries.regime_switching(
        transition=[[0.9, 0.1], [0.1, 0.9]], means=[0.0, 1.0], stds=[1.0, 2.0]
    )
    batch = model.sample(3, rng=1, sizes={"time": LENGTH}, keep="all")
    assert torch.isfinite(model.log_prob(batch)).all()


def test_vector_autoregressive() -> None:
    coefficients = torch.tensor([[0.5, 0.1], [0.0, 0.5]])
    model = timeseries.vector_auto_regressive(coefficients, noise_std=1.0, warmup=0)
    batch = model.sample(3, rng=1, sizes={"time": LENGTH})
    value = batch["value"]
    past = torch.cat([torch.zeros(3, 1, 2), value[:, :-1]], dim=1)
    expected = normal(past @ coefficients.T).log_prob(value).sum((1, 2))
    assert objects_are_allclose(model.log_prob(batch), expected)


@pytest.mark.parametrize(
    ("process", "reason"),
    [
        (processes.AutoRegressive([0.5]), r"steps of the warmup are not observed"),
        (processes.Garch(warmup=0), r"its input 'init.value' is random"),
        (processes.AutoRegressive([0.5], warmup=0, max_abs_value=1.0), r"cannot be inverted"),
    ],
)
def test_no_exact_density(process: Expr, reason: str) -> None:
    model, batch = sample(process)
    with pytest.raises(NotImplementedError, match=reason):
        model.log_prob(batch)

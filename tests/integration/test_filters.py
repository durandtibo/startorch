r"""Compare the particle filter with the exact filters."""

from __future__ import annotations

from coola.equality import objects_are_allclose

from startorch import Model
from startorch.datasets.timeseries import linear_gaussian_state_space
from startorch.laws import Bernoulli, Normal
from startorch.processes import Markov, Scan, prev
from startorch.queries import kalman_filter

#################################
#     Integration of filters    #
#################################


def test_particle_filter_as_kalman_filter() -> None:
    matrices = {"transition": [[0.9, 0.2], [0.0, 0.7]], "observation": [[1.0, 0.5]]}
    stds = {"state_noise_std": 0.3, "observation_noise_std": 0.5, "init_std": 1.0}
    model = linear_gaussian_state_space(**matrices, **stds)
    value = model.sample(3, sizes={"time": 20}, rng=1)["value"]
    exact = kalman_filter(value, **matrices, **stds)
    estimate = model.filter("state", {"value": value}, num_particles=20000, rng=2)
    assert objects_are_allclose(estimate.mean, exact.mean, atol=0.05)


def test_particle_filter_as_forward_filter() -> None:
    chain = Model({"s": Markov([[0.9, 0.1], [0.2, 0.8]], init=[0.9, 0.1]), "y": Normal(mean="s")})
    value = chain.sample(3, sizes={"time": 10}, rng=1)["y"]
    # the same chain as a recurrence, whose state before the first step is 0
    states = Scan(init={"x": 0.0}, step={"x": 1.0 * Bernoulli(0.1 + 0.7 * prev("x"))}, output="x")
    estimate = Model({"s": states, "y": Normal(mean="s")}).filter(
        "s", {"y": value}, num_particles=20000, rng=2
    )
    assert objects_are_allclose(estimate.mean, chain.filter("s", {"y": value})[..., 1], atol=0.03)

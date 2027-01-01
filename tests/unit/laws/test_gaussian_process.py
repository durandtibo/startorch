from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.core import Model
from startorch.core.keys import Keys
from startorch.laws import GaussianProcess, Normal
from startorch.laws.kernels import RBF, Matern


def keys(num_examples: int) -> Keys:
    return Keys((1, 2), torch.arange(num_examples))


#####################################
#     Tests for GaussianProcess     #
#####################################


def test_gaussian_process_repr() -> None:
    assert "(noise_std): 0.001" in repr(GaussianProcess())


def test_gaussian_process_shape() -> None:
    assert GaussianProcess(shape=(3,)).sample(2, sizes={"time": 5}, rng=1).shape == (2, 5, 3)


@pytest.mark.parametrize(("num_examples", "length"), [(0, 3), (2, 0)])
def test_gaussian_process_empty(num_examples: int, length: int) -> None:
    values = GaussianProcess().sample(num_examples, sizes={"time": length}, rng=1)
    assert values.shape == (num_examples, length)


def test_gaussian_process_prefix() -> None:
    process = GaussianProcess(RBF(length_scale=3.0))
    long = process.sample(4, sizes={"time": 20}, rng=1)
    assert objects_are_allclose(process.sample(4, sizes={"time": 10}, rng=1), long[:, :10])


def test_gaussian_process_covariance() -> None:
    values = GaussianProcess(Matern(nu=0.5, variance=2.0), noise_std=0.0).sample(
        20000, sizes={"time": 3}, rng=1
    )
    # 2 * exp(-distance)
    expected = torch.tensor([[2.0, 0.7358, 0.2707], [0.7358, 2.0, 0.7358], [0.2707, 0.7358, 2.0]])
    assert torch.allclose(torch.cov(values.T), expected, atol=0.08)


def test_gaussian_process_step() -> None:
    values = GaussianProcess(Matern(nu=0.5), step=10.0).sample(20000, sizes={"time": 2}, rng=1)
    assert torch.corrcoef(values.T)[0, 1].item() == pytest.approx(0.0, abs=0.02)


def test_gaussian_process_static_mean() -> None:
    values = GaussianProcess(mean=Normal(shape=(2,))).sample(3, sizes={"time": 4}, rng=1)
    assert values.shape == (3, 4, 2)


def test_gaussian_process_temporal_mean() -> None:
    low = GaussianProcess(mean=Normal(axes="time")).sample(3, sizes={"time": 4}, rng=1)
    assert low.shape == (3, 4)


def test_gaussian_process_log_prob() -> None:
    process = GaussianProcess(Matern(nu=0.5), noise_std=0.1)
    model = Model({"x": process})
    batch = model.sample(3, sizes={"time": 4}, rng=1)
    times = torch.arange(4.0)
    covariance = torch.exp(-(times[:, None] - times[None]).abs()) + 0.01 * torch.eye(4)
    expected = torch.distributions.MultivariateNormal(torch.zeros(4), covariance).log_prob(
        batch["x"]
    )
    assert objects_are_allclose(model.log_prob(batch), expected, atol=1e-4)


def test_gaussian_process_log_prob_ignores_padding() -> None:
    model = Model({"x": GaussianProcess(mean=1.0)})
    batch = model.sample(8, sizes={"time": (2, 6)}, rng=1)
    first = {"x": batch["x"][:1, : batch["time_mask"][0].sum()]}
    assert objects_are_allclose(model.log_prob(batch)[:1], model.log_prob(first), atol=1e-4)


def test_gaussian_process_transform_of_zeros() -> None:
    values = GaussianProcess().transform(torch.zeros(2, 3), torch.full((2, 3), 5.0))
    assert objects_are_equal(values, torch.full((2, 3), 5.0))


def test_gaussian_process_noise_prefix() -> None:
    process = GaussianProcess()
    long = process.noise((2, 40), keys=keys(2))
    short = process.noise((2, 3), keys=keys(2))
    assert objects_are_equal(short, long[:, :3])


def test_gaussian_process_noise_moments() -> None:
    noise = GaussianProcess().noise((100, 200), keys=keys(100))
    assert torch.allclose(
        torch.stack([noise.mean(), noise.std()]), torch.tensor([0.0, 1.0]), atol=0.02
    )


def test_gaussian_process_not_positive_definite() -> None:
    with pytest.raises(ValueError, match=r"increase `noise_std`"):
        GaussianProcess(RBF(length_scale=100.0), noise_std=0.0).sample(1, sizes={"time": 50})


@pytest.mark.parametrize(("name", "value"), [("noise_std", -1.0), ("step", 0.0)])
def test_gaussian_process_incorrect_argument(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        GaussianProcess(**{name: value})


def test_gaussian_process_incorrect_kernel() -> None:
    with pytest.raises(TypeError, match=r"Kernel"):
        GaussianProcess(1.0)


################################
#     Tests for _factorize     #
################################


def test_factorize_reconstructs_the_covariance() -> None:
    law = GaussianProcess(RBF(), noise_std=0.5)
    factor = law._factorize(2)
    # the variance is the one of the kernel plus the noise, 1 + 0.25
    assert objects_are_allclose(
        torch.diagonal(factor @ factor.T), torch.tensor([1.25, 1.25], dtype=torch.float64)
    )


def test_factorize_empty() -> None:
    assert GaussianProcess(RBF())._factorize(0).shape == (0, 0)


def test_factorize_not_positive_definite() -> None:
    law = GaussianProcess(RBF(length_scale=1e6), noise_std=0.0)
    with pytest.raises(ValueError, match=r"not positive definite"):
        law._factorize(100)

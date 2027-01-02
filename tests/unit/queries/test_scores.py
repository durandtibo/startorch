from __future__ import annotations

import pytest

from startorch import Model
from startorch.core import Ref
from startorch.datasets.tabular import (
    blobs_classification,
    checkerboard_classification,
    classification,
    hypercube_classification,
    multi_label,
)
from startorch.laws import Categorical, Normal
from startorch.queries import bayes_accuracy, oracle_crps, oracle_log_score
from startorch.queries.scores import find_role

###############################
#     Tests for find_role     #
###############################


def test_find_role() -> None:
    assert find_role(make_regression(), "input") == ("x",)


def test_find_role_none() -> None:
    assert find_role(Model({"x": Normal()}), "target") == ()


####################################
#     Tests for bayes_accuracy     #
####################################


def accuracy(model: object, **kwargs: object) -> float:
    return bayes_accuracy(model, **kwargs)


def make_regression() -> Model:
    return Model({"x": Normal(), "y": Normal("x", 0.5)}, roles={"x": "input", "y": "target"})


def test_bayes_accuracy_two_blobs() -> None:
    # the accuracy of two unit blobs at a distance of 2 is ndtr(1)
    value = accuracy(blobs_classification([[0.0], [2.0]]), num_examples=50000, rng=1)
    assert value == pytest.approx(0.8413, abs=0.005)


def test_bayes_accuracy_shifted_model() -> None:
    model = blobs_classification([[0.0], [2.0]]).update(feature=2.0 * Ref("feature") + 1.0)
    assert accuracy(model, num_examples=50000, rng=1) == pytest.approx(0.8413, abs=0.005)


@pytest.mark.parametrize(
    "dataset",
    [
        blobs_classification([[0.0, 0.0], [1.0, 2.0]], cluster_std=[[1.0, 0.5], [2.0, 1.0]]),
        classification(num_classes=3, weights=[1.0, 2.0, 3.0]),
        hypercube_classification(num_classes=3, feature_size=4, noise_std=0.8),
    ],
)
def test_bayes_accuracy_matches_the_empirical_accuracy(dataset: object) -> None:
    batch = dataset.sample(20000, rng=2, keep="all")
    given = ["feature", *(n for n, var in dataset.graph.schema.items() if var.shared)]
    predicted = dataset.posterior("target", {name: batch[name] for name in given}).argmax(dim=1)
    empirical = (predicted == batch["target"]).float().mean().item()
    assert accuracy(dataset, num_examples=20000, rng=1) == pytest.approx(empirical, abs=0.02)


def test_bayes_accuracy_multi_label() -> None:
    dataset = multi_label(num_labels=3)
    batch = dataset.sample(20000, rng=2, keep="all")
    given = ["feature", *(n for n, var in dataset.graph.schema.items() if var.shared)]
    predicted = dataset.posterior("target", {name: batch[name] for name in given}).argmax(dim=-1)
    empirical = (predicted == batch["target"]).float().mean().item()
    assert accuracy(dataset, num_examples=20000, rng=1) == pytest.approx(empirical, abs=0.02)


def test_bayes_accuracy_deterministic_target() -> None:
    model = checkerboard_classification()
    assert bayes_accuracy(model, observed=("position",), num_examples=10, rng=1) == 1.0


def test_bayes_accuracy_hypercube_without_noise() -> None:
    dataset = hypercube_classification(num_classes=3, feature_size=3)
    assert accuracy(dataset, num_examples=10, rng=1) == 1.0


def test_bayes_accuracy_same_seed() -> None:
    dataset = classification()
    assert accuracy(dataset, num_examples=100, rng=3) == accuracy(dataset, num_examples=100, rng=3)


def test_bayes_accuracy_unknown_variable() -> None:
    with pytest.raises(ValueError, match=r"Unknown variables: \['x'\]"):
        bayes_accuracy(classification(), observed=("x",))


def test_bayes_accuracy_missing_latent_variable() -> None:
    model = checkerboard_classification(noise_std=0.1)
    with pytest.raises(ValueError, match=r"give its value"):
        accuracy(model, num_examples=2)


def test_bayes_accuracy_incorrect_num_examples() -> None:
    with pytest.raises(ValueError, match=r"num_examples"):
        accuracy(classification(), num_examples=0)


def test_bayes_accuracy_given_target() -> None:
    model = Model({"x": Normal(), "y": Categorical([1.0, 1.0])}, roles={"x": "input"})
    assert bayes_accuracy(model, target="y", num_examples=10, rng=1) == 0.5


def test_bayes_accuracy_no_input() -> None:
    with pytest.raises(ValueError, match=r"nothing to predict from"):
        bayes_accuracy(Model({"y": Categorical([1.0, 1.0])}), target="y")


def test_bayes_accuracy_no_target() -> None:
    with pytest.raises(ValueError, match=r"one target"):
        bayes_accuracy(Model({"y": Categorical([1.0, 1.0])}))


def test_bayes_accuracy_two_targets() -> None:
    model = Model(
        {"a": Categorical([1.0, 1.0]), "b": Categorical([1.0, 1.0])},
        roles={"a": "target", "b": "target"},
    )
    with pytest.raises(ValueError, match=r"one target"):
        bayes_accuracy(model)


######################################
#     Tests for oracle_log_score     #
######################################


def test_oracle_log_score() -> None:
    # the entropy of a Normal of std 0.5 is 0.7258
    score = oracle_log_score(make_regression(), num_examples=50000, rng=1)
    assert score == pytest.approx(0.7258, abs=0.01)


def test_oracle_log_score_same_seed() -> None:
    model = make_regression()
    assert oracle_log_score(model, rng=1) == oracle_log_score(model, rng=1)


def test_oracle_log_score_no_target() -> None:
    with pytest.raises(ValueError, match=r"role 'target'"):
        oracle_log_score(Model({"x": Normal()}))


def test_oracle_log_score_incorrect_num_examples() -> None:
    with pytest.raises(ValueError, match=r"num_examples"):
        oracle_log_score(make_regression(), num_examples=0)


#################################
#     Tests for oracle_crps     #
#################################


def test_oracle_crps() -> None:
    # the CRPS of a Normal of std s against its own draws is s / sqrt(pi) = 0.2821
    score = oracle_crps(make_regression(), num_examples=2000, num_samples=200, rng=1)
    assert score == pytest.approx(0.2821, abs=0.01)


def test_oracle_crps_same_seed() -> None:
    model = make_regression()
    assert oracle_crps(model, num_examples=10, rng=1) == oracle_crps(model, num_examples=10, rng=1)


def test_oracle_crps_no_target() -> None:
    with pytest.raises(ValueError, match=r"role 'target'"):
        oracle_crps(Model({"x": Normal()}))


def test_oracle_crps_target_not_a_law() -> None:
    model = Model({"x": Normal(), "y": Ref("x") + 1.0}, roles={"y": "target"})
    with pytest.raises(NotImplementedError, match=r"not a law"):
        oracle_crps(model, num_examples=2)


@pytest.mark.parametrize("name", ["num_examples", "num_samples"])
def test_oracle_crps_incorrect_size(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        oracle_crps(make_regression(), **{name: 0})

from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.core.var import Var
from startorch.datasets.tabular import (
    blobs_classification,
    checkerboard_classification,
    classification,
    hypercube_classification,
    make_uniform_blobs,
    multi_label,
    sparse_parity,
)
from startorch.datasets.tabular.classification import RandomMask

#############################################
#     Tests for classification datasets     #
#############################################


def test_classification_batch() -> None:
    batch = classification(feature_size=6).sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.int64),
        "feature": (torch.Size([4, 6]), torch.float32),
    }


def test_classification_no_example() -> None:
    assert classification(feature_size=6).sample(0, rng=1)["target"].shape[0] == 0


def test_classification_same_seed() -> None:
    model = classification(feature_size=6)
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_classification_different_seeds() -> None:
    model = classification(feature_size=6)
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_classification_config_round_trip() -> None:
    model = classification(feature_size=6)
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_blobs_batch() -> None:
    batch = blobs_classification([[0.0, 0.0], [5.0, 5.0]]).sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.int64),
        "feature": (torch.Size([4, 2]), torch.float32),
    }


def test_blobs_no_example() -> None:
    assert blobs_classification([[0.0, 0.0], [5.0, 5.0]]).sample(0, rng=1)["target"].shape[0] == 0


def test_blobs_same_seed() -> None:
    model = blobs_classification([[0.0, 0.0], [5.0, 5.0]])
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_blobs_different_seeds() -> None:
    model = blobs_classification([[0.0, 0.0], [5.0, 5.0]])
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_blobs_config_round_trip() -> None:
    model = blobs_classification([[0.0, 0.0], [5.0, 5.0]])
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_checkerboard_batch() -> None:
    batch = checkerboard_classification().sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.int64),
        "feature": (torch.Size([4, 2]), torch.float32),
    }


def test_checkerboard_no_example() -> None:
    assert checkerboard_classification().sample(0, rng=1)["target"].shape[0] == 0


def test_checkerboard_same_seed() -> None:
    model = checkerboard_classification()
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_checkerboard_different_seeds() -> None:
    model = checkerboard_classification()
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_checkerboard_config_round_trip() -> None:
    model = checkerboard_classification()
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_hypercube_batch() -> None:
    batch = hypercube_classification(num_classes=3, feature_size=4, noise_std=0.1).sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.int64),
        "feature": (torch.Size([4, 4]), torch.float32),
    }


def test_hypercube_no_example() -> None:
    assert (
        hypercube_classification(num_classes=3, feature_size=4, noise_std=0.1)
        .sample(0, rng=1)["target"]
        .shape[0]
        == 0
    )


def test_hypercube_same_seed() -> None:
    model = hypercube_classification(num_classes=3, feature_size=4, noise_std=0.1)
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_hypercube_different_seeds() -> None:
    model = hypercube_classification(num_classes=3, feature_size=4, noise_std=0.1)
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_hypercube_config_round_trip() -> None:
    model = hypercube_classification(num_classes=3, feature_size=4, noise_std=0.1)
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_multilabel_batch() -> None:
    batch = multi_label().sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4, 5]), torch.int64),
        "feature": (torch.Size([4, 10]), torch.float32),
    }


def test_multilabel_no_example() -> None:
    assert multi_label().sample(0, rng=1)["target"].shape[0] == 0


def test_multilabel_same_seed() -> None:
    model = multi_label()
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_multilabel_different_seeds() -> None:
    model = multi_label()
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_multilabel_config_round_trip() -> None:
    model = multi_label()
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_classification_without_redundant_and_useless_features() -> None:
    model = classification(feature_size=2, redundant_size=0)
    assert model.sample(4, rng=1)["feature"].shape == (4, 2)


def test_classification_redundant_features_are_combinations() -> None:
    feature = classification(feature_size=4).sample(100, rng=1)["feature"]
    assert torch.linalg.matrix_rank(feature).item() == 2


def test_classification_weights() -> None:
    target = classification(weights=[0.0, 1.0]).sample(100, rng=1)["target"]
    assert target.unique().tolist() == [1]


def test_blobs_small_std() -> None:
    batch = blobs_classification([[0.0], [5.0]], cluster_std=1e-6).sample(20, rng=1)
    assert torch.allclose(batch["feature"][:, 0], 5.0 * batch["target"], atol=1e-4)


def test_blobs_integer_centers() -> None:
    batch = blobs_classification([[1, 2]], cluster_std=[[1.0, 1.0]]).sample(3, rng=1)
    assert batch["feature"].dtype == torch.float32


def test_checkerboard_target() -> None:
    batch = checkerboard_classification().sample(100, rng=1)
    assert torch.equal(batch["target"], batch["feature"].floor().long().sum(dim=1) % 2)


def test_checkerboard_noise() -> None:
    batch = checkerboard_classification(noise_std=1.0).sample(1000, rng=1)
    assert bool((batch["feature"] < 0).any())


def test_hypercube_vertices() -> None:
    batch = hypercube_classification(num_classes=3, feature_size=4).sample(20, rng=1)
    assert torch.equal(batch["feature"], torch.eye(3, 4)[batch["target"]])


def test_classification_too_few_classes() -> None:
    with pytest.raises(ValueError, match=r"num_classes"):
        classification(num_classes=1)


def test_classification_too_many_informative() -> None:
    with pytest.raises(ValueError, match=r"lower or equal"):
        classification(feature_size=3)


def test_classification_wrong_number_of_weights() -> None:
    with pytest.raises(ValueError, match=r"`weights` has to have 2 values"):
        classification(weights=[1.0])


def test_classification_negative_class_sep() -> None:
    with pytest.raises(ValueError, match=r"class_sep"):
        classification(class_sep=-1.0)


def test_blobs_vector_centers() -> None:
    with pytest.raises(ValueError, match=r"centers"):
        blobs_classification([1.0])


def test_blobs_without_centers() -> None:
    with pytest.raises(ValueError, match=r"at least one center"):
        blobs_classification(torch.zeros(0, 2))


def test_blobs_boolean_std() -> None:
    with pytest.raises(TypeError, match=r"cluster_std"):
        blobs_classification([[1.0]], cluster_std=True)


def test_blobs_std_shape() -> None:
    with pytest.raises(ValueError, match=r"do not match"):
        blobs_classification([[1.0]], cluster_std=[1.0])


def test_blobs_zero_std() -> None:
    with pytest.raises(ValueError, match=r"cluster_std"):
        blobs_classification([[1.0]], cluster_std=0.0)


def test_checkerboard_one_square() -> None:
    with pytest.raises(ValueError, match=r"num_squares"):
        checkerboard_classification(num_squares=1)


def test_hypercube_too_few_features() -> None:
    with pytest.raises(ValueError, match=r"feature_size"):
        hypercube_classification(num_classes=3, feature_size=2)


def test_multilabel_no_label() -> None:
    with pytest.raises(ValueError, match=r"num_labels"):
        multi_label(num_labels=0)


def test_multilabel_negative_scale() -> None:
    with pytest.raises(ValueError, match=r"scale"):
        multi_label(scale=-1.0)


########################################
#     Tests for make_uniform_blobs     #
########################################


def test_make_uniform_blobs_shape() -> None:
    model = make_uniform_blobs(num_clusters=4, feature_size=3, random_seed=1)
    assert model._get_repr_args()["centers"].shape == (4, 3)


def test_make_uniform_blobs_range() -> None:
    centers = make_uniform_blobs(num_clusters=100, random_seed=1)._get_repr_args()["centers"]
    assert bool(((centers >= -10) & (centers < 10)).all())


def test_make_uniform_blobs_no_cluster() -> None:
    with pytest.raises(ValueError, match=r"num_clusters"):
        make_uniform_blobs(num_clusters=0, random_seed=1)


###################################
#     Tests for the posterior     #
###################################


def test_classification_shared_shapes() -> None:
    schema = classification(num_classes=3, informative_size=4, redundant_size=2).graph.schema
    assert (schema["centers"].shape, schema["combinations"].shape) == ((3, 4), (4, 2))


def test_multi_label_shared_shapes() -> None:
    schema = multi_label(num_labels=3, feature_size=4).graph.schema
    assert (schema["weights"].shape, schema["bias"].shape) == ((4, 3), (3,))


def test_classification_posterior_at_a_center() -> None:
    dataset = classification(class_sep=100.0, feature_size=2, redundant_size=0)
    centers = dataset.sample(1, rng=1, keep="all")["centers"]
    values = {"informative": centers, "centers": centers}
    assert objects_are_allclose(dataset.posterior("target", values), torch.eye(2))


def test_blobs_classification_posterior_uses_the_std() -> None:
    dataset = blobs_classification([[0.0], [0.0]], cluster_std=[[1.0], [3.0]])
    # the densities at the center are proportional to 1 / std
    assert objects_are_allclose(
        dataset.posterior("target", {"feature": torch.tensor([[0.0]])}),
        torch.tensor([[0.75, 0.25]]),
    )


def test_hypercube_classification_posterior_with_noise() -> None:
    dataset = hypercube_classification(num_classes=2, feature_size=2, noise_std=1.0)
    assert objects_are_allclose(
        dataset.posterior("target", {"feature": torch.tensor([[1.0, 1.0]])}),
        torch.tensor([[0.5, 0.5]]),
    )


def test_multi_label_posterior_without_scale() -> None:
    dataset = multi_label(num_labels=2, feature_size=3, scale=0.0)
    shared = dataset.sample(1, rng=1, keep="all")
    values = {"feature": torch.ones(1, 3), "weights": shared["weights"], "bias": shared["bias"]}
    probabilities = dataset.posterior("target", values)[..., 1]
    assert objects_are_allclose(probabilities, torch.sigmoid(shared["bias"])[None])


def test_classification_weights_not_iterable() -> None:
    with pytest.raises(TypeError, match=r"weights must be an instance of .*Iterable"):
        classification(weights=1.0)


##################################
#     Tests for sparse_parity     #
##################################


def test_sparse_parity_target_is_the_parity_of_the_relevant_bits() -> None:
    batch = sparse_parity(feature_size=8, num_relevant=3).sample(100, rng=1, keep="all")
    expected = batch["feature"][:, batch["mask"].bool()].sum(dim=1).long() % 2
    assert objects_are_equal(batch["target"], expected)


def test_sparse_parity_balanced_classes() -> None:
    batch = sparse_parity().sample(10000, rng=1)
    assert batch["target"].float().mean().item() == pytest.approx(0.5, abs=0.03)


def test_sparse_parity_mask_selects_the_relevant_bits() -> None:
    batch = sparse_parity(feature_size=8, num_relevant=3).sample(1, rng=1, keep="all")
    assert batch["mask"].sum().item() == 3.0


def test_sparse_parity_posterior() -> None:
    dataset = sparse_parity(feature_size=2, num_relevant=2)
    values = {"feature": torch.tensor([[1, 0]]), "mask": torch.ones(2)}
    assert dataset.posterior("target", values).tolist() == [[0.0, 1.0]]


################################
#     Tests for RandomMask     #
################################


def test_random_mask_apply() -> None:
    mask = RandomMask(2).apply(torch.tensor([[0.3, 0.1, 0.9, 0.2]]))
    assert objects_are_equal(mask, torch.tensor([[0.0, 1.0, 0.0, 1.0]]))


def test_random_mask_infer() -> None:
    assert RandomMask(1).infer(Var("float", (3,))) == Var("float", (3,))


@pytest.mark.parametrize(
    ("name", "value"), [("feature_size", 0), ("num_relevant", 0), ("num_relevant", 21)]
)
def test_sparse_parity_incorrect_argument(name: str, value: int) -> None:
    with pytest.raises(ValueError, match=name):
        sparse_parity(**{name: value})

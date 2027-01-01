from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.tabular import MixedTable
from startorch.datasets.tabular.mixed import CategoryEffects

#####################################
#     Tests for CategoryEffects     #
#####################################


def test_category_effects_apply() -> None:
    effects = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[10.0, 20.0], [30.0, 40.0]]])
    assert objects_are_equal(
        CategoryEffects().apply(torch.tensor([[0, 1], [1, 0]]), effects.expand(2, 2, 2, 2)),
        torch.tensor([[31.0, 42.0], [13.0, 24.0]]),
    )


def test_category_effects_infer() -> None:
    inferred = CategoryEffects().infer(Var("int", (3,)), Var("float", (3, 4, 2)))
    assert inferred == Var("float", (2,))


@pytest.mark.parametrize("shape", [(3, 4), (2, 4, 2)])
def test_category_effects_infer_incorrect_effects(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"The effects have to have the shape"):
        CategoryEffects().infer(Var("int", (3,)), Var("float", shape))


################################
#     Tests for MixedTable     #
################################


def test_mixed_table_schema() -> None:
    assert MixedTable(num_categories=7, seed=1).schema == {
        "numerical": Var("float", (5,)),
        "categorical": Var("int", (3,), categories=7),
        "target": Var("int", (), categories=2),
    }


def test_mixed_table_target_depends_on_categories() -> None:
    dataset = MixedTable(num_numerical=1, num_categorical=1, num_categories=2, seed=3)
    batch = dataset.sample(20000, rng=1)
    rates = [
        batch["target"][batch["categorical"][:, 0] == category].float().mean().item()
        for category in range(2)
    ]
    assert abs(rates[0] - rates[1]) > 0.1


def test_mixed_table_seed() -> None:
    first = MixedTable(seed=1).sample(100, rng=1)
    second = MixedTable(seed=2).sample(100, rng=1)
    assert not torch.equal(first["target"], second["target"])


def test_mixed_table_log_prob() -> None:
    dataset = MixedTable(seed=1)
    assert torch.isfinite(dataset.log_prob(dataset.sample(8, rng=1))).all()


@pytest.mark.parametrize(
    ("name", "value"),
    [("num_numerical", 0), ("num_categorical", 0), ("num_categories", 1), ("num_classes", 1)],
)
def test_mixed_table_incorrect_argument(name: str, value: int) -> None:
    with pytest.raises(ValueError, match=name):
        MixedTable(seed=1, **{name: value})


def test_mixed_table_long_tail() -> None:
    dataset = MixedTable(num_categorical=1, num_categories=3, exponent=1.0, seed=1)
    categories = dataset.sample(20000, rng=1)["categorical"]
    # 1 / (1 + 1 / 2 + 1 / 3)
    assert (categories == 0).float().mean().item() == pytest.approx(0.5454, abs=0.02)


def test_mixed_table_high_cardinality() -> None:
    dataset = MixedTable(num_categories=5000, exponent=1.0, seed=1)
    assert int(dataset.sample(1000, rng=1)["categorical"].max()) > 1000


def test_mixed_table_incorrect_exponent() -> None:
    with pytest.raises(ValueError, match=r"exponent"):
        MixedTable(exponent=-1.0, seed=1)

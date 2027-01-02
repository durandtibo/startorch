from __future__ import annotations

from types import SimpleNamespace

import pytest
from coola.equality import objects_are_equal

from startorch.core.factory import RecipeInfo, recipe_info
from startorch.datasets import DatasetInfo, catalogue, listing
from startorch.datasets.listing import _find_datasets
from startorch.datasets.relational import user_item_events
from startorch.datasets.tabular import linear_regression, make_uniform_blobs


def make_info(name: str) -> DatasetInfo:
    return catalogue()[name]


###############################
#     Tests for catalogue     #
###############################


def test_catalogue_of_domain() -> None:
    assert objects_are_equal(
        catalogue(domain="relational"),
        {
            "user_item_events": DatasetInfo(
                name="user_item_events",
                domain="relational",
                factory=user_item_events,
                metadata=recipe_info(user_item_events),
            )
        },
    )


def test_catalogue_is_sorted() -> None:
    names = list(catalogue())
    assert names == sorted(names)


def test_catalogue_has_every_domain() -> None:
    assert {info.domain for info in catalogue().values()} == {
        "causal",
        "decision",
        "events",
        "graphs",
        "reasoning",
        "relational",
        "sequence",
        "tabular",
        "timeseries",
    }


def test_catalogue_ignores_functions_that_are_not_recipes() -> None:
    assert make_uniform_blobs.__name__ not in catalogue()


def test_catalogue_unknown_domain() -> None:
    with pytest.raises(ValueError, match=r"domain"):
        catalogue(domain="unknown")


def test_catalogue_duplicate_names(monkeypatch: pytest.MonkeyPatch) -> None:
    entry = DatasetInfo("same", "causal", linear_regression, RecipeInfo())
    monkeypatch.setattr(listing, "_find_datasets", lambda _: [entry])
    with pytest.raises(ValueError, match=r"Several datasets have the same name: \['same'\]"):
        catalogue()


####################################
#     Tests for _find_datasets     #
####################################


def test_find_datasets() -> None:
    assert [info.name for info in _find_datasets("relational")] == ["user_item_events"]


def test_find_datasets_only_recipes(monkeypatch: pytest.MonkeyPatch) -> None:
    module = SimpleNamespace(__all__=["plain"], plain=print)
    monkeypatch.setattr(listing.importlib, "import_module", lambda _: module)
    assert _find_datasets("fake") == []


#################################
#     Tests for DatasetInfo     #
#################################


def test_dataset_info_difficulty() -> None:
    assert make_info("matrix_game").difficulty == ("num_actions", "noise_std")


def test_dataset_info_model_uses_the_example() -> None:
    assert make_info("linear_regression").model().schema["feature"].shape == (2,)


def test_dataset_info_model_replaces_the_example() -> None:
    model = make_info("linear_regression").model(weights=[1.0, 2.0, 3.0])
    assert model.schema["feature"].shape == (3,)


def test_dataset_info_model_invalid_argument() -> None:
    with pytest.raises(TypeError, match=r"unexpected keyword argument"):
        make_info("matrix_game").model(unknown=1)


def test_dataset_info_sizes() -> None:
    info = make_info("adding")
    assert info.sizes(info.model()) == {"time": 100}


def test_dataset_info_sizes_without_axis() -> None:
    info = make_info("swiss_roll")
    assert info.sizes(info.model()) is None


def test_dataset_info_sizes_missing() -> None:
    info = DatasetInfo("adding", "sequence", make_info("adding").factory, RecipeInfo())
    with pytest.raises(ValueError, match=r"no default size for the axes \['time'\]"):
        info.sizes(info.model())


def test_dataset_info_roles() -> None:
    assert make_info("linear_regression").roles() == {"target": "target", "feature": "input"}


def test_dataset_info_dimensions() -> None:
    assert make_info("linear_regression").dimensions() == {"target": (), "feature": (2,)}


def test_dataset_info_dimensions_with_axis() -> None:
    assert make_info("adding").dimensions() == {"input": ("time", 2), "target": ()}

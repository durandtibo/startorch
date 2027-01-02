from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from startorch.core.expr import Ref
from startorch.datasets.base import DatasetModel, add_noise
from startorch.datasets.causal import treatment_effect
from startorch.datasets.tabular import LinearRegression
from startorch.laws import Normal

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class Fixed(DatasetModel):
    def __init__(self, value: float = 1.0) -> None:
        super().__init__(value=value)

    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        return {"hidden": self._args["value"], "x": Ref("hidden") * 2.0}, ["x"]


##################################
#     Tests for DatasetModel     #
##################################


def test_dataset_model_outputs() -> None:
    assert Fixed().sample(2)["x"].tolist() == [2.0, 2.0]


def test_dataset_model_repr() -> None:
    assert repr(Fixed(3.0)) == "Fixed(value=3.0)"


def test_dataset_model_is_abstract() -> None:
    with pytest.raises(TypeError, match=r"abstract"):
        DatasetModel()


###############################
#     Tests for add_noise     #
###############################


def test_add_noise_without_noise() -> None:
    value = Ref("x")
    assert add_noise(value, 0.0) is value


def test_add_noise_std() -> None:
    model = add_noise(Normal(std=1e-6, shape=(2,)), 3.0, (2,))
    assert model.sample(20000, rng=1).std().item() == pytest.approx(3.0, abs=0.05)


def test_dataset_model_roles_of_the_names() -> None:
    schema = LinearRegression(weights=[1.0]).graph.schema
    assert (schema["feature"].role, schema["target"].role) == ("input", "target")


def test_dataset_model_roles_of_the_class() -> None:
    assert treatment_effect().graph.schema["effect"].role == "latent"


def test_dataset_model_roles_kept_by_do() -> None:
    assert treatment_effect().do(treatment=1).graph.schema["effect"].role == "latent"

from __future__ import annotations

import pytest

from startorch import Model
from startorch.queries import ModelQueries, condition, log_prob, posterior, resample

##################################
#     Tests for ModelQueries     #
##################################


@pytest.mark.parametrize(
    ("name", "function"),
    [
        ("condition", condition),
        ("log_prob", log_prob),
        ("posterior", posterior),
        ("resample", resample),
    ],
)
def test_model_queries(name: str, function: object) -> None:
    assert getattr(ModelQueries(), name) is function


def test_model_queries_of_the_models() -> None:
    assert isinstance(Model.queries, ModelQueries)

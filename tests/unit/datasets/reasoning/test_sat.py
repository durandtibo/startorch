from __future__ import annotations

import pytest
import torch

from startorch.datasets.reasoning import k_sat
from startorch.datasets.reasoning.sat import _assignment, random_clauses, solve_sat

####################################
#     Tests for random_clauses     #
####################################


def test_random_clauses_distinct_variables() -> None:
    uniform = torch.rand(8, 20, 5, generator=torch.Generator().manual_seed(0))
    clauses = random_clauses.apply(uniform, torch.zeros(8, 20, 3).long())
    assert torch.all(clauses.sort(dim=-1).values.diff(dim=-1) > 0)


###############################
#     Tests for solve_sat     #
###############################


def test_solve_sat_unsatisfiable() -> None:
    assert solve_sat.apply(torch.tensor([[[1], [-1]]]), num_variables=2).tolist() == [[0, 0, 0]]


###########################
#     Tests for k_sat     #
###########################


def test_k_sat_solution_satisfies_the_clauses() -> None:
    batch = k_sat().sample(64, rng=1)
    clauses = batch["clauses"]
    index = (clauses.abs() - 1).flatten(1)
    values = batch["solution"].gather(1, index).view_as(clauses).bool() ^ (clauses < 0)
    assert torch.equal(values.any(dim=-1).all(dim=-1), batch["target"].bool())


def test_k_sat_has_both_answers() -> None:
    assert k_sat().sample(64, rng=1)["target"].unique().tolist() == [0, 1]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"num_variables": 17}, r"num_variables"), ({"num_variables": 2}, r"k")],
)
def test_k_sat_incorrect(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        k_sat(**kwargs)


#################################
#     Tests for _assignment     #
#################################


def test_assignment() -> None:
    assert _assignment.apply(torch.tensor([[1, 0, 1]])).tolist() == [[0, 1]]

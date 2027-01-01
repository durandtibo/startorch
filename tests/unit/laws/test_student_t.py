from __future__ import annotations

import pytest
import torch

from startorch.laws import StudentT

##############################
#     Tests for StudentT     #
##############################


def test_student_t_mean() -> None:
    values = StudentT(df=10.0, loc=1.0).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(1.0, abs=0.05)


def test_student_t_log_prob() -> None:
    value = StudentT(df=1.0).log_prob(
        torch.tensor(0.0), torch.tensor(1.0), torch.tensor(0.0), torch.tensor(1.0)
    )
    assert value.item() == pytest.approx(-1.1447299)


def test_student_t_incorrect_df() -> None:
    with pytest.raises(ValueError, match=r"`df`"):
        StudentT(df=0.0)

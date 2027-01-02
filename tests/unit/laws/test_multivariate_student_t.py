from __future__ import annotations

import pytest
import torch

from startorch.laws import MultivariateStudentT

##########################################
#     Tests for MultivariateStudentT     #
##########################################


EYE = [[1.0, 0.0], [0.0, 1.0]]


def test_multivariate_student_t_shape() -> None:
    law = MultivariateStudentT(3.0, [0.0, 0.0], EYE, shape=(4,))
    assert law.sample(2, rng=1).shape == (2, 4, 2)


def test_multivariate_student_t_log_prob() -> None:
    value = MultivariateStudentT(1.0, [0.0, 0.0], EYE).log_prob(
        torch.zeros(2), torch.tensor(1.0), torch.zeros(2), torch.eye(2)
    )
    # log(1 / (2 * pi))
    assert value.item() == pytest.approx(-1.8378770664093453)


def test_multivariate_student_t_incorrect_size() -> None:
    with pytest.raises(ValueError, match=r"has to be of size"):
        MultivariateStudentT(3.0, [0.0], EYE).sample(1, rng=1)


def test_multivariate_student_t_not_positive_definite() -> None:
    with pytest.raises(ValueError, match=r"positive definite"):
        MultivariateStudentT(3.0, [0.0, 0.0], [[1.0, 2.0], [2.0, 1.0]])

from __future__ import annotations

import pytest
import torch

from startorch.op.utils import validate_has_dimension

############################################
#     Tests for validate_has_dimension     #
############################################


@pytest.mark.parametrize("size", [(1,), (0,), (2, 3)])
def test_validate_has_dimension(size: tuple[int, ...]) -> None:
    validate_has_dimension(torch.ones(size))


def test_validate_has_dimension_scalar() -> None:
    with pytest.raises(ValueError, match=r"at least 1 dimension"):
        validate_has_dimension(torch.tensor(1.0))

r"""Compare the processes of ``startorch.temporal`` with the ones of
``startorch.sequence`` that they replace."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from startorch import sequence, temporal

if TYPE_CHECKING:
    from startorch.core.expr import Expr
    from startorch.core.generator import Generator

TRANSITION = [[0.9, 0.1], [0.5, 0.5]]
CASES = [
    (temporal.Arma(ar=[0.5], ma=[0.3]), sequence.Arma(ar=[0.5], ma=[0.3])),
    (temporal.Garch(), sequence.Garch()),
    (temporal.LogisticMap(), sequence.LogisticMap()),
    (temporal.OrnsteinUhlenbeck(), sequence.OrnsteinUhlenbeck()),
    (temporal.Wiener(), sequence.Wiener()),
    (temporal.PoissonProcess(), sequence.PoissonProcess()),
    (temporal.HawkesProcess(), sequence.HawkesProcess()),
    (temporal.ColoredNoise(), sequence.ColoredNoise()),
    (temporal.Markov(TRANSITION), sequence.Markov(torch.tensor(TRANSITION))),
]


@pytest.mark.parametrize(("expr", "generator"), CASES)
def test_process_has_the_same_moments(expr: Expr, generator: Generator) -> None:
    values = expr.sample(20000, length=50, rng=1).float()
    expected = generator.generate((20000, 50), rng=torch.Generator().manual_seed(2)).float()
    scale = expected.std(dim=0).clamp(min=0.05)
    error = torch.cat(
        [
            (values.mean(dim=0) - expected.mean(dim=0)) / scale,
            (values.std(dim=0) - expected.std(dim=0)) / scale,
        ]
    )
    assert error.abs().max().item() < 0.1

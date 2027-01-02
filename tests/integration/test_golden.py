r"""Check that the values of the datasets do not change, beyond rounding.

The golden values were recorded before the recurrences ran as lowered
programs. To record them again after a change that is meant to change the
values, run ``python -m tests.integration.test_golden``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from startorch.datasets import catalogue

PATH = Path(__file__).parent / "golden.json"
DATASETS = catalogue()


def summarize(name: str) -> dict[str, list[float]]:
    r"""Summarize the values of a batch of a dataset.

    Args:
        name: The name of the dataset.

    Returns:
        The mean and the first value of each variable.
    """
    info = DATASETS[name]
    model = info.model()
    # long enough for the datasets that need a minimum number of steps
    sizes = dict.fromkeys(info.sizes(model) or {}, 12)
    batch = model.sample(3, sizes=sizes or None, rng=1, keep="all")
    return {
        key: [value.double().mean().item(), value.flatten()[0].item()]
        for key, value in batch.items()
    }


@pytest.mark.parametrize("name", DATASETS)
def test_golden_values(name: str) -> None:
    golden = json.loads(PATH.read_text())[name]
    values = summarize(name)
    assert list(values) == list(golden)
    # the tolerance covers the rounding of other platforms
    assert values == {
        key: pytest.approx(value, rel=1e-3, abs=1e-3) for key, value in golden.items()
    }


if __name__ == "__main__":
    PATH.write_text(
        json.dumps({name: summarize(name) for name in DATASETS}, separators=(",", ":")) + "\n"
    )

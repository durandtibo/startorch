r"""Measure the time that the expressions with a loop over time take.

Usage: ``python benchmarks/speed.py [--batch-size 64] [--seq-len 1000]``
"""

from __future__ import annotations

import argparse
import sys
import timeit
from typing import TYPE_CHECKING

import torch
from coola.random import make_torch_generator

from startorch import processes
from startorch.datasets import sequence, timeseries

if TYPE_CHECKING:
    from collections.abc import Callable


def make_samplers() -> dict[str, Callable[..., object]]:
    r"""Make the functions to measure.

    ``Wiener`` has no loop over time: it is the reference.

    Returns:
        The functions by name. Each one samples a batch from a batch
            size, a sequence length and a random number generator.
    """
    expressions = {
        "Wiener": processes.Wiener(),
        "Arma": processes.Arma(ar=[0.5]),
        "AutoRegressive": processes.AutoRegressive([0.5, -0.2], max_abs_value=10.0),
        "Garch": processes.Garch(),
        "HawkesProcess": processes.HawkesProcess(),
        "LogisticMap": processes.LogisticMap(),
        "Markov (2 states)": processes.Markov(torch.ones(2, 2)),
        "Markov (100 states)": processes.Markov(torch.ones(100, 100)),
        "OrnsteinUhlenbeck": processes.OrnsteinUhlenbeck(),
        "Lorenz": timeseries.Lorenz(),
        "NGram": sequence.NGram(seed=1),
        "VectorAutoRegressive": timeseries.VectorAutoRegressive([[0.5, 0.1], [0.0, 0.5]]),
    }
    return {
        name: lambda batch_size, seq_len, rng, expr=expr: expr.sample(
            batch_size, sizes={"time": seq_len}, rng=rng
        )
        for name, expr in expressions.items()
    }


def measure(batch_size: int, seq_len: int, *, repeat: int = 7) -> dict[str, float]:
    r"""Measure the sampling of a batch by each function on the CPU.

    Args:
        batch_size: The batch size.
        seq_len: The sequence length.
        repeat: The number of measures, of which the best is kept.

    Returns:
        The time in milliseconds of each function.
    """
    times = {}
    for name, sample in make_samplers().items():
        rng = make_torch_generator(1)
        seconds = timeit.repeat(
            lambda sample=sample, rng=rng: sample(batch_size, seq_len, rng),
            number=1,
            repeat=repeat,
        )
        times[name] = 1000.0 * min(seconds)
    return times


def main() -> None:
    r"""Print the time of each function."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=1000)
    args = parser.parse_args()
    for name, time in measure(args.batch_size, args.seq_len).items():
        sys.stdout.write(f"{name:<22} {time:8.2f} ms\n")


if __name__ == "__main__":
    main()

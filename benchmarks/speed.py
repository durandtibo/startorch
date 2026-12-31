r"""Measure the time that the generators with a loop over time take.

Usage: ``python benchmarks/speed.py [--batch-size 64] [--seq-len 1000]``
"""

from __future__ import annotations

import argparse
import sys
import timeit
from typing import TYPE_CHECKING

import torch
from coola.random import make_torch_generator

from startorch import example, sequence, tensor

if TYPE_CHECKING:
    from startorch.example import ExampleGenerator
    from startorch.tensor import TensorGenerator


def make_generators() -> dict[str, TensorGenerator | ExampleGenerator]:
    r"""Make the generators to measure.

    ``Wiener`` has no loop over time: it is the reference.

    Returns:
        The generators by name.
    """
    return {
        "Wiener": sequence.Wiener(),
        "Arma": sequence.Arma(ar=[0.5]),
        "AutoRegressive": sequence.AutoRegressive(
            value=tensor.Normal(),
            coefficient=tensor.Uniform(-1.0, 1.0),
            noise=tensor.Normal(),
            order=2,
            max_abs_value=10.0,
        ),
        "Garch": sequence.Garch(),
        "HawkesProcess": sequence.HawkesProcess(),
        "LogisticMap": sequence.LogisticMap(),
        "Markov (2 states)": sequence.Markov(torch.ones(2, 2)),
        "Markov (100 states)": sequence.Markov(torch.ones(100, 100)),
        "OrnsteinUhlenbeck": sequence.OrnsteinUhlenbeck(),
        "Lorenz": example.Lorenz(),
        "NGram": example.NGram(),
        "VectorAutoRegressive": example.VectorAutoRegressive([[0.5, 0.1], [0.0, 0.5]]),
    }


def measure(batch_size: int, seq_len: int, *, repeat: int = 7) -> dict[str, float]:
    r"""Measure the generation of a batch by each generator on the CPU.

    Args:
        batch_size: The batch size.
        seq_len: The sequence length.
        repeat: The number of measures, of which the best is kept.

    Returns:
        The time in milliseconds of each generator.
    """
    times = {}
    for name, generator in make_generators().items():
        rng = make_torch_generator(1)
        seconds = timeit.repeat(
            lambda generator=generator, rng=rng: generator.generate((batch_size, seq_len), rng=rng),
            number=1,
            repeat=repeat,
        )
        times[name] = 1000.0 * min(seconds)
    return times


def main() -> None:
    r"""Print the time of each generator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=1000)
    args = parser.parse_args()
    for name, time in measure(args.batch_size, args.seq_len).items():
        sys.stdout.write(f"{name:<22} {time:8.2f} ms\n")


if __name__ == "__main__":
    main()

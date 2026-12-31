r"""Check that the package works without NumPy, which is an optional
dependency."""

from __future__ import annotations

import multiprocessing

# A ``None`` entry in ``sys.modules`` makes ``import numpy`` fail, as if it was not installed.
SCRIPT = """
import sys
sys.modules["numpy"] = None

import startorch.data
import startorch.mechanism
import startorch.plot
import startorch.transformer.example
from startorch.example import make_uniform_blobs
from startorch.sequence import Markov
from startorch.tensor import Multinomial

Markov([[1, 1], [1, 1]]).generate((2, 3))
Multinomial([1, 2]).generate((3,))
make_uniform_blobs().generate((2,))
"""


def test_import_and_generate_without_numpy() -> None:
    # A spawned process is a new interpreter, where nothing has imported NumPy or startorch yet.
    process = multiprocessing.get_context("spawn").Process(target=exec, args=(SCRIPT, {}))
    process.start()
    process.join()
    assert process.exitcode == 0

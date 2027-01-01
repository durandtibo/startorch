r"""Check that the package works without NumPy, which is an optional
dependency."""

from __future__ import annotations

import multiprocessing

# A ``None`` entry in ``sys.modules`` makes ``import numpy`` fail, as if it was not installed.
SCRIPT = """
import sys
sys.modules["numpy"] = None

import startorch.data
import startorch.ops
import startorch.plot
from startorch.datasets.tabular import make_uniform_blobs
from startorch.laws import Categorical
from startorch.processes import Markov

Markov([[1, 1], [1, 1]]).sample(2, sizes={"time": 3})
Categorical([1.0, 2.0]).sample(3)
make_uniform_blobs(random_seed=1).sample(2)
"""


def test_import_and_generate_without_numpy() -> None:
    # A spawned process is a new interpreter, where nothing has imported NumPy or startorch yet.
    process = multiprocessing.get_context("spawn").Process(target=exec, args=(SCRIPT, {}))
    process.start()
    process.join()
    assert process.exitcode == 0

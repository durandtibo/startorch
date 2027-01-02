from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING

import torch
from coola.equality import objects_are_equal

from startorch.data import Dataset
from startorch.datasets.tabular import swiss_roll

if TYPE_CHECKING:
    from pathlib import Path


def test_main_as_a_module(tmp_path: Path) -> None:
    dataset = Dataset(swiss_roll(), num_examples=5, seed=1)
    (tmp_path / "config.json").write_text(json.dumps(dataset.to_config()))
    subprocess.run(  # the command is the interpreter of the tests
        [sys.executable, "-m", "startorch", "config.json", "--output", "data"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    batch = torch.load(tmp_path / "data" / "shard-00000.pt", weights_only=True)
    assert objects_are_equal(batch, dataset.generate(range(5)))

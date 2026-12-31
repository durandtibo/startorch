from __future__ import annotations

import runpy
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest

SCRIPT = Path(__file__).parents[2] / "benchmarks" / "speed.py"

###########################################
#     Integration tests of benchmarks     #
###########################################


def test_benchmark_measures_every_generator() -> None:
    benchmark = runpy.run_path(str(SCRIPT))
    times = benchmark["measure"](2, 8, repeat=1)
    assert list(times) == list(benchmark["make_generators"]())


def test_benchmark_script_prints_times(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["speed.py", "--batch-size", "2", "--seq-len", "8"])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    assert "Wiener" in capsys.readouterr().out

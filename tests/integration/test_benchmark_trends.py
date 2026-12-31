from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest

DEV = Path(__file__).parents[2] / "dev"

##############################################
#     Integration tests of trend scripts     #
##############################################


@pytest.mark.parametrize("name", ["benchmark_trend", "benchmark_import_trend"])
def test_trend_script_runs(
    name: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", [name, str(tmp_path)])
    runpy.run_path(str(DEV / f"{name}.py"), run_name="__main__")
    assert capsys.readouterr().err == ""

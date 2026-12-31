from __future__ import annotations

import runpy
from pathlib import Path

import pytest
from invoke import Program

SCRIPT = Path(__file__).parents[2] / "tasks.py"

######################################
#     Integration tests of tasks     #
######################################


@pytest.mark.parametrize(
    ("name", "command"),
    [
        ("test.benchmark-import", "test_import_benchmark.py"),
        ("test.notebooks", "python -m pytest --nbmake"),
        ("doc.generate-generator-list", "python dev/generate_generator_list.py"),
    ],
)
def test_task_runs_its_command(name: str, command: str, capsys: pytest.CaptureFixture[str]) -> None:
    program = Program(namespace=runpy.run_path(str(SCRIPT))["ns"])
    program.run(["inv", "--dry", name], exit=False)
    assert command in capsys.readouterr().out

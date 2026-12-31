from __future__ import annotations

import runpy
from pathlib import Path
from unittest.mock import Mock, call

SCRIPT = Path(__file__).parents[3] / "tasks.py"
TASKS = runpy.run_path(str(SCRIPT))

###############################
#     Tests for notebooks     #
###############################


def test_notebooks_command() -> None:
    context = Mock()
    TASKS["notebooks"](context)
    assert context.run.call_args_list == [
        call("python -m pytest --nbmake --nbmake-timeout=600 notebooks", pty=True)
    ]


#############################################
#     Tests for generate_generator_list     #
#############################################


def test_generate_generator_list_command() -> None:
    context = Mock()
    TASKS["generate_generator_list"](context)
    assert context.run.call_args_list == [call("python dev/generate_generator_list.py", pty=True)]

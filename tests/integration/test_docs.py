r"""Check the code of the user guide pages."""

from __future__ import annotations

import doctest
import re
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
PAGES = sorted((ROOT / "docs" / "docs" / "guide").glob("*.md"))


def extract_blocks(text: str) -> str:
    r"""Get the code of the ``pycon`` blocks of a Markdown page."""
    return "\n".join(re.findall(r"^```pycon\n(.*?)^```", text, flags=re.MULTILINE | re.DOTALL))


def test_extract_blocks() -> None:
    assert extract_blocks("a\n```pycon\n>>> 1\n1\n```\nb\n```shell\nls\n```\n") == ">>> 1\n1\n"


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)
def test_user_guide_page(page: Path) -> None:
    test = doctest.DocTestParser().get_doctest(
        extract_blocks(page.read_text()), {}, page.name, str(page), 0
    )
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)
    assert runner.run(test).failed == 0


def test_generator_list_is_up_to_date() -> None:
    module = runpy.run_path(str(ROOT / "dev" / "generate_generator_list.py"))
    assert module["PATH"].read_text() == module["make_page"]()

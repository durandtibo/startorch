from __future__ import annotations

import pytest

from startorch.random import DOMAINS, functions

#############################
#     Tests for DOMAINS     #
#############################


def test_domains_has_one_entry_per_law() -> None:
    assert set(DOMAINS) == set(functions.__all__)


@pytest.mark.parametrize("law", DOMAINS)
def test_domains_names_are_parameters_of_the_law(law: str) -> None:
    assert set(DOMAINS[law]) <= set(getattr(functions, law).__annotations__)

r"""Skip the benchmarks unless they are explicitly requested.

The benchmarks take several seconds, so they are not run with the other
tests. Run them with ``inv test.benchmark`` (``--benchmark-only``).
"""

from __future__ import annotations

import pytest

IMPORT_RESULTS = pytest.StashKey[dict[str, dict]]()


@pytest.fixture
def import_results(request: pytest.FixtureRequest) -> dict[str, dict]:
    r"""Return the dict where the import benchmarks save their
    results."""
    return request.config.stash.setdefault(IMPORT_RESULTS, {})


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    r"""Show the import time of each import, measured inside a fresh
    interpreter."""
    results = terminalreporter.config.stash.get(IMPORT_RESULTS, {})
    if not results:
        return
    terminalreporter.section("Import time (ms)")
    for statement, r in sorted(results.items(), key=lambda item: item[1]["median"]):
        terminalreporter.write_line(
            f"{statement:<45} min {r['min'] * 1000:8.1f}   median {r['median'] * 1000:8.1f}   "
            f"modules {r['num_modules']:5d}   {', '.join(r['optional_libraries'])}"
        )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("benchmark_only"):
        return
    skip = pytest.mark.skip(reason="benchmarks only run with --benchmark-only")
    for item in items:
        if "tests/benchmarks" in item.nodeid:
            item.add_marker(skip)

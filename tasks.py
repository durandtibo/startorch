r"""Define the tasks that are executed with invoke."""

from __future__ import annotations

from invoke import Context, Task
from invoke_tasklib import make_ns

__all__ = ["ns"]

ns = make_ns()


def notebooks(c: Context) -> None:
    r"""Execute the notebooks, to check that they follow the API."""
    c.run("python -m pytest --nbmake --nbmake-timeout=600 notebooks", pty=True)


def benchmark_import(c: Context) -> None:
    r"""Run the import time benchmarks."""
    c.run(
        "python -m pytest tests/benchmarks/test_import_benchmark.py --benchmark-only",
        pty=True,
    )


def generate_generator_list(c: Context) -> None:
    r"""Generate the page that lists the generators and the
    transformers."""
    c.run("python dev/generate_generator_list.py", pty=True)


ns.collections["test"].add_task(Task(benchmark_import, name="benchmark-import"))
ns.collections["test"].add_task(Task(notebooks, name="notebooks"))
ns.collections["doc"].add_task(Task(generate_generator_list, name="generate-generator-list"))

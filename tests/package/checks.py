r"""Check that the installed ``startorch`` package works.

The script is run by the CI against a package that is *installed* (built
from the source distribution or the wheel, or downloaded from PyPI), not
against the source tree. It is a standalone script, not a pytest module:
it must run in an environment where only ``startorch`` (and the requested
extras) are installed, so it does not import ``pytest`` or
``startorch.testing``, and it does not import an optional library at
module level.

Usage::

    python tests/package/checks.py                      # no extra
    python tests/package/checks.py --extra matplotlib   # matplotlib is required
    python tests/package/checks.py --extra all          # every extra is required

A check on an optional library is skipped (and reported as skipped) when
the library is not installed, unless the extra that provides it was
requested with ``--extra``: then a missing library is a failure.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import logging
import pkgutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

import startorch
from startorch import constants as ct
from startorch.example import CirclesClassification
from startorch.random import rand_uniform
from startorch.sequence import RandUniform as SRandUniform
from startorch.tensor import RandUniform as TRandUniform
from startorch.timeseries import SequenceTimeSeries

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import FunctionType

logger = logging.getLogger(__name__)

PACKAGE = "startorch"

# Extra name -> module that the extra installs.
EXTRA_MODULES = {"matplotlib": "matplotlib", "plotly": "plotly"}

# Modules that must not be imported by ``import startorch.<module>``.
LAZY_MODULES = ("pytest", *sorted(EXTRA_MODULES.values()))

# ``startorch.testing`` imports ``pytest``, which is not a dependency of the package.
IMPORT_EXCLUDED = ("startorch.testing",)

REQUIRED_EXTRAS: set[str] = set()


class SkipCheckError(Exception):
    r"""Raised by a check that cannot run in this environment."""


def is_installed(module: str) -> bool:
    r"""Indicate if a module can be imported, without importing it."""
    return importlib.util.find_spec(module) is not None


def require(extra: str) -> None:
    r"""Make sure a check can run with the library of an extra.

    Args:
        extra: The name of the extra.

    Raises:
        SkipCheckError: If the library is not installed and the extra
            was not requested.
        ModuleNotFoundError: If the library is not installed and the
            extra was requested.
    """
    module = EXTRA_MODULES[extra]
    if is_installed(module):
        return
    if extra in REQUIRED_EXTRAS:
        msg = f"the extra {extra!r} was requested but {module!r} is not installed"
        raise ModuleNotFoundError(msg)
    msg = f"{module!r} is not installed"
    raise SkipCheckError(msg)


#################################
#     Checks of the package     #
#################################


def is_editable_install() -> bool:
    r"""Indicate if ``startorch`` is installed in editable mode (PEP
    610)."""
    text = importlib.metadata.distribution(PACKAGE).read_text("direct_url.json")
    return bool(text) and bool(json.loads(text or "{}").get("dir_info", {}).get("editable"))


def check_install_location() -> None:
    r"""Check that ``startorch`` is imported from the installed package,
    not from the source tree.

    An editable install is imported from the source tree by design, so
    the check is skipped.
    """
    if is_editable_install():
        msg = "editable install"
        raise SkipCheckError(msg)

    location = Path(startorch.__file__).resolve()
    source_tree = Path(__file__).resolve().parents[2] / "src"
    assert source_tree not in location.parents, (
        f"startorch is imported from the source tree: {location}"
    )


def check_metadata() -> None:
    r"""Check the metadata of the installed distribution."""
    metadata = importlib.metadata.metadata(PACKAGE)
    assert metadata["Name"] == PACKAGE
    assert metadata["Requires-Python"], "Requires-Python is missing"
    assert metadata["License-Expression"] or metadata["License"], "the license is missing"
    installed = importlib.metadata.version(PACKAGE)
    assert installed != "0.0.0", "the version is the fallback of an uninstalled package"


def check_distribution_files() -> None:
    r"""Check that the license is shipped."""
    files = {str(f) for f in importlib.metadata.files(PACKAGE) or []}
    assert any(f.endswith("LICENSE") for f in files), "LICENSE is missing"


def check_extras_installed() -> None:
    r"""Check that the distribution of each requested extra is
    installed."""
    missing = []
    for extra in sorted(REQUIRED_EXTRAS):
        try:
            importlib.metadata.version(extra)
        except importlib.metadata.PackageNotFoundError:
            missing.append(extra)
    assert not missing, f"the packages of the extras are not installed: {missing}"


def check_import_all_modules() -> None:
    r"""Check that every module of the package can be imported.

    This catches a module that is missing from the sdist or the wheel. A
    module of a backend (for example ``startorch.plot.matplotlib``)
    imports its library, so it may fail with ``ModuleNotFoundError`` if
    the library is not installed and its extra was not requested.
    """
    package = importlib.import_module(PACKAGE)
    required = {EXTRA_MODULES[e] for e in REQUIRED_EXTRAS}
    failures = []
    for info in pkgutil.walk_packages(package.__path__, prefix=f"{PACKAGE}."):
        if info.name.startswith(IMPORT_EXCLUDED):
            continue
        try:
            importlib.import_module(info.name)
        except ModuleNotFoundError as exc:
            missing = (exc.name or "").split(".")[0]
            if missing not in EXTRA_MODULES.values() or missing in required:
                failures.append(f"{info.name}: {type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001  an import can raise anything
            failures.append(f"{info.name}: {type(exc).__name__}: {exc}")
    assert not failures, "failed to import:\n" + "\n".join(failures)


def check_lazy_imports() -> None:
    r"""Check that importing the subpackages does not import the
    optional libraries (nor ``pytest``)."""
    package = importlib.import_module(PACKAGE)
    for info in pkgutil.iter_modules(package.__path__, prefix=f"{PACKAGE}."):
        if not info.name.startswith(IMPORT_EXCLUDED):
            importlib.import_module(info.name)
    imported = [name for name in LAZY_MODULES if name in sys.modules]
    assert not imported, f"imported by the package at import time: {imported}"


def check_imports() -> None:
    r"""Check that all main package objects can be imported
    correctly."""
    objects_to_import = [
        "startorch.example.CirclesClassification",
        "startorch.random.rand_uniform",
        "startorch.sequence.RandUniform",
        "startorch.tensor.RandUniform",
        "startorch.timeseries.SequenceTimeSeries",
    ]
    for a in objects_to_import:
        module_path, name = a.rsplit(".", maxsplit=1)
        module = importlib.import_module(module_path)
        assert getattr(module, name, None) is not None, f"Failed to import {a}"


################################
#     Checks of the features   #
################################


def check_example() -> None:
    logger.info("Checking startorch.example package...")
    data = CirclesClassification().generate(batch_size=12)
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (12,)
    assert data[ct.TARGET].dtype == torch.long
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert data[ct.FEATURE].shape == (12, 2)
    assert data[ct.FEATURE].dtype == torch.float


def check_random() -> None:
    logger.info("Checking startorch.random package...")
    assert isinstance(rand_uniform(low=0.0, high=10.0, size=(4, 12)), torch.Tensor)


def check_sequence() -> None:
    logger.info("Checking startorch.sequence package...")
    seq = SRandUniform().generate(seq_len=12, batch_size=4)
    assert isinstance(seq, torch.Tensor)
    assert seq.shape == (4, 12, 1)


def check_tensor() -> None:
    logger.info("Checking startorch.tensor package...")
    tensor = TRandUniform().generate(size=(4, 12))
    assert isinstance(tensor, Tensor)
    assert tensor.shape == (4, 12)


def check_timeseries() -> None:
    logger.info("Checking startorch.timeseries package...")
    data = SequenceTimeSeries({"value": SRandUniform(), "time": SRandUniform()}).generate(
        seq_len=12, batch_size=4
    )
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data["value"], torch.Tensor)
    assert data["value"].shape == (4, 12, 1)
    assert data["value"].dtype == torch.float
    assert isinstance(data["time"], torch.Tensor)
    assert data["time"].shape == (4, 12, 1)
    assert data["time"].dtype == torch.float


def check_plot_matplotlib() -> None:
    r"""Check that the ``matplotlib`` library can be imported when it is
    requested."""
    require("matplotlib")
    importlib.import_module("matplotlib")


def check_plot_plotly() -> None:
    r"""Check that the ``plotly`` library can be imported when it is
    requested."""
    require("plotly")
    importlib.import_module("plotly")


# ``check_lazy_imports`` is first: it must run before the other checks import
# the optional libraries.
CHECKS: tuple[FunctionType, ...] = (
    check_install_location,
    check_metadata,
    check_distribution_files,
    check_extras_installed,
    check_lazy_imports,
    check_import_all_modules,
    check_imports,
    check_example,
    check_random,
    check_sequence,
    check_tensor,
    check_timeseries,
    check_plot_matplotlib,
    check_plot_plotly,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    r"""Parse the command line arguments.

    Args:
        argv: The arguments. ``None`` means ``sys.argv[1:]``.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        help="extra installed with the package: its library must be importable. "
        "Can be repeated or comma-separated; 'all' means every extra; '' means none.",
    )
    return parser.parse_args(argv)


def get_required_extras(values: Sequence[str]) -> set[str]:
    r"""Get the extras whose library is required.

    Args:
        values: The values of ``--extra``.

    Returns:
        The names of the extras.
    """
    extras = {e.strip() for value in values for e in value.split(",") if e.strip()}
    if "all" in extras:
        extras = (extras - {"all"}) | set(EXTRA_MODULES)
    return extras & set(EXTRA_MODULES)


def main(argv: Sequence[str] | None = None) -> int:
    r"""Run all the package checks.

    Args:
        argv: The command line arguments.

    Returns:
        The exit code: ``0`` if no check failed, ``1`` otherwise.
    """
    REQUIRED_EXTRAS.update(get_required_extras(parse_args(argv).extra))
    logger.info("Required extras: %s", sorted(REQUIRED_EXTRAS) or "none")
    failed, skipped = [], []
    for check in CHECKS:
        name = check.__name__
        try:
            check()
        except SkipCheckError as exc:
            skipped.append(name)
            logger.info("⏭️  %s skipped: %s", name, exc)
        except Exception:
            failed.append(name)
            logger.exception("❌ %s failed", name)
        else:
            logger.info("✅ %s passed", name)
    passed = len(CHECKS) - len(failed) - len(skipped)
    logger.info("%d passed, %d skipped, %d failed", passed, len(skipped), len(failed))
    if failed:
        logger.error("❌ Package check failed: %s", ", ".join(failed))
        return 1
    logger.info("✅ All package checks passed successfully!")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main())

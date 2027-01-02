r"""Contain the command line that saves the dataset of a configuration
in files: ``python -m startorch config.json --output data``."""

from __future__ import annotations

__all__ = ["main"]

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from startorch.data import Dataset, write_shards
from startorch.data.formats import SUFFIXES

if TYPE_CHECKING:
    from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> None:
    r"""Save the dataset of a JSON configuration with ``write_shards``
    and print the paths of the shards.

    Args:
        argv: The arguments of the command line. ``None`` means the
            ones of the process.

    Raises:
        SystemExit: if the arguments, the configuration or the output
            directory are not valid.

    Example usage:

    ```pycon

    >>> import json, tempfile
    >>> from pathlib import Path
    >>> from startorch.__main__ import main
    >>> from startorch.data import Dataset
    >>> from startorch.datasets.tabular import swiss_roll
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     config = Path(tmp) / "config.json"
    ...     dataset = Dataset(swiss_roll(), num_examples=10, seed=1)
    ...     _ = config.write_text(json.dumps(dataset.to_config()))
    ...     main([str(config), "--output", str(Path(tmp) / "data")])
    ...
    /.../shard-00000.pt

    ```
    """
    parser = _make_parser()
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config.read_text())
        shards = write_shards(
            Dataset.resolve(config),
            args.output,
            shard_size=args.shard_size,
            num_workers=args.num_workers,
            file_format=args.file_format,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exception:
        parser.error(str(exception))
    for shard in shards:
        sys.stdout.write(f"{shard}\n")


def _make_parser() -> argparse.ArgumentParser:
    r"""Make the parser of the command line.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        prog="python -m startorch",
        description="Save the dataset of a JSON configuration in files. The configuration "
        "can import and call any class or function: only use a file that you trust.",
    )
    parser.add_argument("config", type=Path, help="the JSON configuration of a Dataset")
    parser.add_argument("--output", type=Path, required=True, help="the output directory")
    parser.add_argument("--shard-size", type=int, default=10_000, help="examples in a shard")
    parser.add_argument("--num-workers", type=int, default=0, help="writing processes")
    parser.add_argument(
        "--format", dest="file_format", choices=tuple(SUFFIXES), default="pt", help="file format"
    )
    return parser


if __name__ == "__main__":
    main()

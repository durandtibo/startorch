from __future__ import annotations

import json
import runpy
import sys
from typing import TYPE_CHECKING

import pytest

from startorch.__main__ import _make_parser, main
from startorch.core import Model
from startorch.data import Dataset
from startorch.laws import Normal

if TYPE_CHECKING:
    from pathlib import Path


def write_config(path: Path) -> Path:
    config = path / "config.json"
    dataset = Dataset(Model({"x": Normal()}), num_examples=5, seed=1)
    config.write_text(json.dumps(dataset.to_config()))
    return config


##########################
#     Tests for main     #
##########################


def test_main_prints_the_shards(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    main([str(write_config(tmp_path)), "--output", str(tmp_path / "data"), "--shard-size", "3"])
    assert capsys.readouterr().out.splitlines() == [
        str(tmp_path / "data" / "shard-00000.pt"),
        str(tmp_path / "data" / "shard-00001.pt"),
    ]


def test_main_format(tmp_path: Path) -> None:
    main(
        [str(write_config(tmp_path)), "--output", str(tmp_path / "data"), "--format", "webdataset"]
    )
    assert (tmp_path / "data" / "shard-00000.tar").is_file()


def test_main_missing_config(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit, match=r"2"):
        main([str(tmp_path / "missing.json"), "--output", str(tmp_path / "data")])
    assert "No such file" in capsys.readouterr().err


@pytest.mark.parametrize("content", ["not json", "[1]"])
def test_main_invalid_config(tmp_path: Path, content: str) -> None:
    (tmp_path / "config.json").write_text(content)
    with pytest.raises(SystemExit, match=r"2"):
        main([str(tmp_path / "config.json"), "--output", str(tmp_path / "data")])
    assert not (tmp_path / "data").exists()


def test_main_run_as_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = str(tmp_path / "data")
    monkeypatch.setattr(sys, "argv", ["startorch", str(write_config(tmp_path)), "--output", output])
    # the module is run again, without the one that the tests imported
    monkeypatch.delitem(sys.modules, "startorch.__main__")
    runpy.run_module("startorch", run_name="__main__")
    assert (tmp_path / "data" / "shard-00000.pt").is_file()


##################################
#     Tests for _make_parser     #
##################################


def test_make_parser_defaults() -> None:
    args = _make_parser().parse_args(["config.json", "--output", "data"])
    assert (args.shard_size, args.num_workers, args.file_format) == (10_000, 0, "pt")

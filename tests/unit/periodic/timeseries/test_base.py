from __future__ import annotations

import pytest
from coola.factory import OBJECT_TARGET

from startorch.base import is_config
from startorch.periodic.timeseries import (
    BasePeriodicTimeSeriesGenerator,
    Repeat,
)
from startorch.sequence import RandUniform
from startorch.timeseries import SequenceTimeSeries

####################################################################
#     Tests for is_config with BasePeriodicTimeSeriesGenerator     #
####################################################################


def test_is_config_periodic_timeseries_generator_true() -> None:
    assert is_config(
        {
            OBJECT_TARGET: "startorch.periodic.timeseries.Repeat",
            "generator": {
                OBJECT_TARGET: "startorch.timeseries.SequenceTimeSeries",
                "generators": {
                    "value": {OBJECT_TARGET: "startorch.sequence.RandUniform"},
                    "time": {OBJECT_TARGET: "startorch.sequence.RandUniform"},
                },
            },
        },
        BasePeriodicTimeSeriesGenerator,
    )


def test_is_config_periodic_timeseries_generator_false() -> None:
    assert not is_config({OBJECT_TARGET: "torch.nn.Identity"}, BasePeriodicTimeSeriesGenerator)


#############################################################
#     Tests for BasePeriodicTimeSeriesGenerator.resolve     #
#############################################################


def test_periodic_timeseries_generator_resolve_object() -> None:
    generator = Repeat(SequenceTimeSeries({"value": RandUniform(), "time": RandUniform()}))
    assert BasePeriodicTimeSeriesGenerator.resolve(generator) is generator


def test_periodic_timeseries_generator_resolve_dict() -> None:
    assert isinstance(
        BasePeriodicTimeSeriesGenerator.resolve(
            {
                OBJECT_TARGET: "startorch.periodic.timeseries.Repeat",
                "generator": {
                    OBJECT_TARGET: "startorch.timeseries.SequenceTimeSeries",
                    "generators": {
                        "value": {OBJECT_TARGET: "startorch.sequence.RandUniform"},
                        "time": {OBJECT_TARGET: "startorch.sequence.RandUniform"},
                    },
                },
            }
        ),
        Repeat,
    )


def test_periodic_timeseries_generator_resolve_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"Received object is not a"):
        BasePeriodicTimeSeriesGenerator.resolve(
            {OBJECT_TARGET: "startorch.sequence.RandUniform", "low": 0, "high": 10}
        )

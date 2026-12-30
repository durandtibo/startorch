import pytest
from coola.factory import OBJECT_TARGET

from startorch.base import is_config
from startorch.tensor import Integer, Uniform
from startorch.timeseries import (
    BaseTimeSeriesGenerator,
    SequenceTimeSeries,
)

############################################################
#     Tests for is_config with BaseTimeSeriesGenerator     #
############################################################


def test_is_config_timeseries_generator_true() -> None:
    assert is_config(
        {
            OBJECT_TARGET: "startorch.timeseries.SequenceTimeSeries",
            "generators": {
                "value": {
                    OBJECT_TARGET: "startorch.tensor.Integer",
                    "low": 0,
                    "high": 10,
                },
                "time": {OBJECT_TARGET: "startorch.tensor.Uniform"},
            },
        },
        BaseTimeSeriesGenerator,
    )


def test_is_config_timeseries_generator_false() -> None:
    assert not is_config({OBJECT_TARGET: "torch.nn.Identity"}, BaseTimeSeriesGenerator)


#####################################################
#     Tests for BaseTimeSeriesGenerator.resolve     #
#####################################################


def test_timeseries_generator_resolve_object() -> None:
    generator = SequenceTimeSeries({"value": Integer(0, 10), "time": Uniform()})
    assert BaseTimeSeriesGenerator.resolve(generator) is generator


def test_timeseries_generator_resolve_dict() -> None:
    assert isinstance(
        BaseTimeSeriesGenerator.resolve(
            {
                OBJECT_TARGET: "startorch.timeseries.SequenceTimeSeries",
                "generators": {
                    "value": {
                        OBJECT_TARGET: "startorch.tensor.Integer",
                        "low": 0,
                        "high": 10,
                    },
                    "time": {OBJECT_TARGET: "startorch.tensor.Uniform"},
                },
            }
        ),
        SequenceTimeSeries,
    )


def test_timeseries_generator_resolve_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"Received object is not a"):
        BaseTimeSeriesGenerator.resolve(
            {OBJECT_TARGET: "startorch.tensor.Integer", "low": 0, "high": 10}
        )

from __future__ import annotations

from functools import partial

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.sequence import ngram
from startorch.datasets.sequence.ngram import NGramCdf, _infer_ngram_tokens, ngram_tokens

##############################
#     Tests for NGramCdf     #
##############################


def test_ngram_cdf_apply() -> None:
    output = NGramCdf(2.0).apply(torch.zeros(1, 2, 4))
    assert objects_are_equal(output, torch.tensor([[[0.25, 0.5, 0.75, 1.0]] * 2]))


def test_ngram_cdf_infer() -> None:
    assert NGramCdf(1.0).infer(Var("float", (2, 4))) == Var("float", (2, 4))


#################################
#     Tests for ngram_tokens     #
#################################


def test_ngram_tokens_apply() -> None:
    # the next token is always the other one
    op = partial(ngram_tokens.apply, num_tokens=2)
    output = op(
        torch.full((1, 3), 0.5),
        torch.zeros(1, 3, dtype=torch.long),
        torch.full((1, 3), 0.5),
        torch.tensor([[0.0, 1.0], [1.0, 1.0]]).expand(1, 3, 2, 2),
    )
    assert objects_are_equal(
        output.unbind(dim=-1), (torch.tensor([[1, 0, 1]]), torch.tensor([[0, 1, 0]]))
    )


def test_ngram_tokens_apply_no_step() -> None:
    empty = torch.zeros(2, 0, dtype=torch.long)
    cdf = torch.zeros(2, 0, 1, 1)
    assert ngram_tokens.apply(empty.float(), empty, empty.float(), cdf, num_tokens=1).shape == (
        2,
        0,
        2,
    )


###########################
#     Tests for ngram     #
###########################


def test_ngram_repr() -> None:
    assert repr(ngram()) == "ngram()"


@pytest.mark.parametrize("size", [(4, 1), (4, 6), (0, 3), (3, 0)])
def test_ngram_sample_shape(size: tuple[int, int]) -> None:
    batch = ngram(num_tokens=3).sample(size[0], sizes={"time": size[1]}, rng=1)
    assert {key: value.shape for key, value in batch.items()} == {"input": size, "target": size}


def test_ngram_sample_target_is_next_token() -> None:
    batch = ngram().sample(4, sizes={"time": 10}, rng=1)
    assert objects_are_equal(batch["target"][:, :-1], batch["input"][:, 1:])


def test_ngram_sample_tokens() -> None:
    inputs = ngram(num_tokens=3, concentration=0.1).sample(100, sizes={"time": 10}, rng=1)["input"]
    assert inputs.unique().tolist() == [0, 1, 2]


def test_ngram_sample_follows_the_table() -> None:
    dataset = ngram(num_tokens=2, order=1, concentration=1.0)
    batch = dataset.sample(20000, sizes={"time": 3}, rng=1)
    cdf = dataset.sample(1, sizes={"time": 3}, rng=1, keep="all")["cdf"]
    probability = 1.0 - cdf[0, 0].item()
    after = batch["input"][:, 1:] == 0
    assert abs(batch["target"][:, 1:][after].float().mean().item() - probability) < 0.02


@pytest.mark.parametrize(
    ("name", "value"), [("num_tokens", 1), ("order", 0), ("concentration", 0.0)]
)
def test_ngram_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        ngram(**{name: value})


@pytest.mark.parametrize("order", [5, 100])
def test_ngram_table_too_large(order: int) -> None:
    with pytest.raises(ValueError, match=r"more than 1000000 values"):
        ngram(order=order)


@pytest.mark.parametrize("name", ["num_tokens", "order"])
def test_ngram_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        ngram(**{name: 1.5})


#########################################
#     Tests for _infer_ngram_tokens     #
#########################################


def test_infer_ngram_tokens() -> None:
    assert _infer_ngram_tokens(num_tokens=6) == Var("int", (2,), categories=6)

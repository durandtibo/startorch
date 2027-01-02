from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.sequence import NGram
from startorch.datasets.sequence.ngram import NGramCdf, NGramTokens

##############################
#     Tests for NGramCdf     #
##############################


def test_ngram_cdf_apply() -> None:
    output = NGramCdf(2.0).apply(torch.zeros(1, 2, 4))
    assert objects_are_equal(output, torch.tensor([[[0.25, 0.5, 0.75, 1.0]] * 2]))


def test_ngram_cdf_infer() -> None:
    assert NGramCdf(1.0).infer(Var("float", (2, 4))) == Var("float", (2, 4))


#################################
#     Tests for NGramTokens     #
#################################


def test_ngram_tokens_apply() -> None:
    # the next token is always the other one
    op = NGramTokens(2)
    output = op.apply(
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
    assert NGramTokens(1).apply(empty.float(), empty, empty.float(), cdf).shape == (2, 0, 2)


###########################
#     Tests for NGram     #
###########################


def test_ngram_repr() -> None:
    assert repr(NGram()) == "NGram(num_tokens=16, order=2, concentration=2.0)"


@pytest.mark.parametrize("size", [(4, 1), (4, 6), (0, 3), (3, 0)])
def test_ngram_sample_shape(size: tuple[int, int]) -> None:
    batch = NGram(num_tokens=3).sample(size[0], sizes={"time": size[1]}, rng=1)
    assert {key: value.shape for key, value in batch.items()} == {"input": size, "target": size}


def test_ngram_sample_target_is_next_token() -> None:
    batch = NGram().sample(4, sizes={"time": 10}, rng=1)
    assert objects_are_equal(batch["target"][:, :-1], batch["input"][:, 1:])


def test_ngram_sample_tokens() -> None:
    inputs = NGram(num_tokens=3, concentration=0.1).sample(100, sizes={"time": 10}, rng=1)["input"]
    assert inputs.unique().tolist() == [0, 1, 2]


def test_ngram_sample_follows_the_table() -> None:
    dataset = NGram(num_tokens=2, order=1, concentration=1.0)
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
        NGram(**{name: value})


@pytest.mark.parametrize("order", [5, 100])
def test_ngram_table_too_large(order: int) -> None:
    with pytest.raises(ValueError, match=r"more than 1000000 values"):
        NGram(order=order)


@pytest.mark.parametrize("name", ["num_tokens", "order"])
def test_ngram_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        NGram(**{name: 1.5})

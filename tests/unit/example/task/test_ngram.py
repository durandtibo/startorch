from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.example.task import NGram

###########################
#     Tests for NGram     #
###########################


def test_ngram_repr() -> None:
    assert str(NGram(seed=1)).startswith("NGram(")


@pytest.mark.parametrize("size", [(2, 5), (0, 5), (2, 0)])
def test_ngram_generate_shape(size: tuple[int, int]) -> None:
    batch = NGram(seed=1).generate(size)
    assert {key: value.shape for key, value in batch.items()} == {"input": size, "target": size}


def test_ngram_generate_target_is_next_token() -> None:
    batch = NGram(seed=1).generate((4, 10), rng=make_torch_generator(1))
    assert objects_are_equal(batch["target"][:, :-1], batch["input"][:, 1:])


def test_ngram_generate_tokens() -> None:
    inputs = NGram(num_tokens=3, concentration=0.1, seed=1).generate(
        (10, 100), rng=make_torch_generator(1)
    )["input"]
    assert inputs.unique().tolist() == [0, 1, 2]


def test_ngram_generate_follows_the_table() -> None:
    generator = NGram(num_tokens=2, order=2, seed=1)
    batch = generator.generate((4000, 50), rng=make_torch_generator(1))
    logits = torch.randn(4, 2, generator=make_torch_generator(1))
    probability = (2.0 * logits).softmax(dim=1)[1, 1].item()
    # the steps after the tokens 0 and then 1
    after = (batch["input"][:, :-1] == 0) & (batch["input"][:, 1:] == 1)
    assert abs(batch["target"][:, 1:][after].float().mean().item() - probability) < 0.02


@pytest.mark.parametrize(("size", "match"), [((4,), "at least 2"), ((2, 4, 1), "at most 2")])
def test_ngram_generate_incorrect_size(size: tuple[int, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        NGram(seed=1).generate(size)


@pytest.mark.parametrize(
    ("name", "value"), [("num_tokens", 1), ("order", 0), ("concentration", 0.0)]
)
def test_ngram_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        NGram(**{"seed": 1, name: value})


@pytest.mark.parametrize("order", [5, 1000])
def test_ngram_table_too_large(order: int) -> None:
    with pytest.raises(ValueError, match=r"more than 1000000 values"):
        NGram(order=order, seed=1)


@pytest.mark.parametrize("name", ["num_tokens", "seed"])
def test_ngram_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        NGram(**{"seed": 1, name: 2.5})

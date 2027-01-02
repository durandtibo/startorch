from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.core import Stream
from startorch.core.stream import _make_stream, _Seed, resolve_device

CPU = torch.device("cpu")


def draw(stream: Stream) -> torch.Tensor:
    return torch.rand(4, generator=stream.torch(CPU))


############################
#     Tests for Stream     #
############################


def test_stream_repr() -> None:
    assert repr(Stream(1, ("a",))) == "Stream(seed=1, path=('a',))"


def test_stream_seed_and_path() -> None:
    stream = Stream(3, ("a", "b"))
    assert (stream.seed, stream.path) == (3, ("a", "b"))


@pytest.mark.parametrize("seed", [1.5, "1"])
def test_stream_incorrect_seed(seed: object) -> None:
    with pytest.raises(TypeError, match=r"seed"):
        Stream(seed)


def test_stream_incorrect_path() -> None:
    with pytest.raises(TypeError, match=r"path"):
        Stream(1, (2,))


def test_stream_equal() -> None:
    assert Stream(1).child("a") == Stream(1, ("a",))


@pytest.mark.parametrize("other", [Stream(2, ("a",)), Stream(1, ("b",)), "Stream"])
def test_stream_not_equal(other: object) -> None:
    assert Stream(1, ("a",)) != other


def test_stream_hash() -> None:
    assert hash(Stream(1).child("a")) == hash(Stream(1, ("a",)))


def test_stream_child() -> None:
    assert Stream(1).child("a").child("b").path == ("a", "b")


def test_stream_child_does_not_change_the_parent() -> None:
    stream = Stream(1)
    stream.child("a")
    assert stream.path == ()


def test_stream_child_incorrect_name() -> None:
    with pytest.raises(TypeError, match=r"name"):
        Stream(1).child(2)


def test_stream_torch_initial_seed() -> None:
    # the first 8 bytes of the SHA-256 of '[1]', shifted by one bit
    assert Stream(1).torch("cpu").initial_seed() == 289725068058742651


@pytest.mark.parametrize(
    ("stream", "seed"),
    [
        (Stream(1).child("x"), 1286838129737143908),
        (Stream(1).child("x").child("y"), 7089539833737045074),
        (Stream(2).child("x"), 139428618498901405),
    ],
)
def test_stream_torch_initial_seed_of_a_path(stream: Stream, seed: int) -> None:
    # golden values: changing them changes the values of every seed
    assert stream.torch("cpu").initial_seed() == seed


def test_stream_torch_same_values() -> None:
    assert objects_are_equal(draw(Stream(1).child("a")), draw(Stream(1).child("a")))


@pytest.mark.parametrize(
    "other", [Stream(2), Stream(1, ("b",)), Stream(1, ("a/b",)), Stream(1, ("a", "b"))]
)
def test_stream_torch_different_values(other: Stream) -> None:
    assert not torch.equal(draw(Stream(1, ("a",))), draw(other))


def test_stream_torch_path_is_hashed_as_a_list() -> None:
    assert not torch.equal(draw(Stream(1, ("a", "b"))), draw(Stream(1, ("a/b",))))


def test_stream_torch_device() -> None:
    assert Stream(1).torch("cpu").device == CPU


def test_stream_from_rng_stream() -> None:
    stream = Stream(1)
    assert Stream.from_rng(stream) is stream


def test_stream_from_rng_seed() -> None:
    assert Stream.from_rng(42) == Stream(42)


def test_stream_from_rng_seed_does_not_use_global_rng() -> None:
    torch.manual_seed(1)
    expected = torch.rand(4)
    torch.manual_seed(1)
    draw(Stream.from_rng(42))
    assert objects_are_equal(torch.rand(4), expected)


def test_stream_from_rng_generator_draws_nothing_without_a_seed_read() -> None:
    rng = make_torch_generator(1)
    Stream.from_rng(rng).child("a")
    assert objects_are_equal(rng.get_state(), make_torch_generator(1).get_state())


def test_stream_from_rng_generator_draws_once() -> None:
    rng = make_torch_generator(1)
    stream = Stream.from_rng(rng)
    stream.child("a").torch(CPU)
    stream.child("b").torch(CPU)
    expected = make_torch_generator(1)
    torch.randint(2**63 - 1, (), generator=expected)
    assert objects_are_equal(rng.get_state(), expected.get_state())


def test_stream_from_rng_generator_same_seed() -> None:
    first = Stream.from_rng(make_torch_generator(1)).seed
    assert Stream.from_rng(make_torch_generator(1)).seed == first


def test_stream_from_rng_generator_advances() -> None:
    rng = make_torch_generator(1)
    assert Stream.from_rng(rng).seed != Stream.from_rng(rng).seed


def test_stream_from_rng_global_generator() -> None:
    torch.manual_seed(1)
    first = Stream.from_rng(None).seed
    torch.manual_seed(1)
    assert Stream.from_rng(None).seed == first


@pytest.mark.parametrize("rng", [1.5, True, "1"])
def test_stream_from_rng_incorrect_type(rng: object) -> None:
    with pytest.raises(TypeError, match=r"rng"):
        Stream.from_rng(rng)


###########################
#     Tests for _Seed     #
###########################


def test_seed_value() -> None:
    assert _Seed(3).value == 3


def test_seed_value_is_drawn_once() -> None:
    seed = _Seed(make_torch_generator(1))
    assert seed.value == seed.value


##################################
#     Tests for _make_stream     #
##################################


def test_make_stream() -> None:
    assert _make_stream(_Seed(1)) == Stream(1)


def test_make_stream_child() -> None:
    parent = Stream(1, ("a",))
    assert _make_stream(_Seed(1), parent=parent, name="b") == Stream(1, ("a", "b"))


####################################
#     Tests for resolve_device     #
####################################


@pytest.mark.parametrize("rng", [None, 1, Stream(1), make_torch_generator(1)])
def test_resolve_device_given(rng: object) -> None:
    assert resolve_device(rng, "meta") == torch.device("meta")


def test_resolve_device_of_generator() -> None:
    with torch.device("meta"):
        assert resolve_device(make_torch_generator(1), None) == CPU


@pytest.mark.parametrize("rng", [None, 1, Stream(1)])
def test_resolve_device_default(rng: object) -> None:
    with torch.device("meta"):
        assert resolve_device(rng, None) == torch.device("meta")


def test_stream_key() -> None:
    assert Stream(1).child("a").key() == Stream(1, ("a",)).key()


def test_stream_key_depends_on_the_path() -> None:
    assert Stream(1).child("a").key() != Stream(1).child("b").key()


def test_stream_key_depends_on_the_seed() -> None:
    assert Stream(1).key() != Stream(2).key()


def test_stream_key_signed_integers() -> None:
    assert all(-(2**63) <= word < 2**63 for word in Stream(1).key())


#############################
#     Tests for _digest     #
#############################


def test_digest_is_deterministic() -> None:
    assert Stream(1).child("a")._digest() == Stream(1).child("a")._digest()


def test_digest_depends_on_the_split_of_the_path() -> None:
    assert Stream(1).child("a").child("b")._digest() != Stream(1).child("a/b")._digest()


def test_digest_depends_on_the_seed() -> None:
    assert Stream(1)._digest() != Stream(2)._digest()


def test_stream_keys_continue_the_numbering() -> None:
    keys = Stream(1).keys()
    first = keys.uniform((2,))
    assert not torch.equal(first, keys.uniform((2,)))


def test_stream_keys_are_the_ones_of_a_single_call() -> None:
    keys = Stream(1).keys()
    parts = torch.cat([keys.uniform((2,)), keys.uniform((2,))])
    assert torch.equal(parts, Stream(1).keys().uniform((4,)))


def test_stream_keys_depend_on_the_path() -> None:
    assert not torch.equal(Stream(1).keys().uniform((4,)), Stream(1, ("a",)).keys().uniform((4,)))


def test_stream_keys_are_on_the_cpu() -> None:
    with torch.device("meta"):
        assert Stream(1).keys().device == torch.device("cpu")

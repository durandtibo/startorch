from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core.keys import (
    Keys,
    NoiseRequest,
    Site,
    _box_muller,
    _fill_group,
    _num_bits,
    _signed,
    _task_keys,
    _to_uniform,
    fill_noise,
    sampling_dtype,
    threefry,
)


def keys(num_examples: int = 4, *, loop: bool = False) -> Keys:
    return Keys((5, 7), torch.arange(num_examples), loop=loop)


##############################
#     Tests for threefry     #
##############################


# the known answers of the library Random123: rounds, counter, key, block
@pytest.mark.parametrize(
    ("rounds", "counter", "key", "expected"),
    [
        (13, (0, 0), (0, 0), (0xF167B032C3B480BD, 0xE91F9FEE4B7A6FB5)),
        (
            13,
            (0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF),
            (0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF),
            (0xCCDEC5C917A874B1, 0x4DF53ABCA26CEB01),
        ),
        (
            13,
            (0x243F6A8885A308D3, 0x13198A2E03707344),
            (0xA4093822299F31D0, 0x082EFA98EC4E6C89),
            (0xC3AAC71561042993, 0x3FE7AE8801AFF316),
        ),
        (20, (0, 0), (0, 0), (0xC2B6E3A8C2C69865, 0x6F81ED42F350084D)),
        (
            20,
            (0x243F6A8885A308D3, 0x13198A2E03707344),
            (0xA4093822299F31D0, 0x082EFA98EC4E6C89),
            (0x263C7D30BB0F0AF1, 0x56BE8361D3311526),
        ),
    ],
)
def test_threefry_known_answers(
    rounds: int, counter: tuple[int, int], key: tuple[int, int], expected: tuple[int, int]
) -> None:
    words = threefry(
        torch.tensor([_signed(counter[0])]),
        torch.tensor([_signed(counter[1])]),
        (_signed(key[0]), _signed(key[1])),
        rounds=rounds,
    )
    assert tuple(word.item() % 2**64 for word in words) == expected


def test_threefry_does_not_change_the_counters() -> None:
    counter = torch.tensor([1, 2])
    threefry(counter, counter, (3, 4))
    assert objects_are_equal(counter, torch.tensor([1, 2]))


##########################
#     Tests for Keys     #
##########################


@pytest.mark.parametrize("method", ["uniform", "normal"])
def test_keys_examples_do_not_depend_on_the_others(method: str) -> None:
    alone = getattr(Keys((5, 7), torch.tensor([2])), method)((1, 3))
    assert objects_are_equal(alone, getattr(keys(), method)((4, 3))[2:3])


@pytest.mark.parametrize("method", ["uniform", "normal"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_keys_longer_values_keep_their_start(method: str, dtype: torch.dtype) -> None:
    short = getattr(keys(), method)((4, 5), dtype=dtype)
    assert objects_are_equal(short, getattr(keys(), method)((4, 11), dtype=dtype)[:, :5])


def test_keys_flattened_steps() -> None:
    steps = keys(2).uniform((6, 2))
    assert objects_are_equal(steps, keys(2).uniform((2, 3, 2)).reshape(6, 2))


@pytest.mark.parametrize("method", ["uniform", "normal"])
def test_keys_loop_draws_the_values_of_one_call(method: str) -> None:
    loop = keys(2, loop=True)
    steps = [getattr(loop, method)((2, 3)) for _ in range(150)]
    assert objects_are_equal(torch.cat(steps, dim=1), getattr(keys(2), method)((2, 450)))


def test_keys_loop_values_are_owned_by_the_caller() -> None:
    loop = keys(1, loop=True)
    loop.uniform((1,)).zero_()
    assert objects_are_equal(loop.uniform((1,)), keys(1).uniform((1, 2))[:, 1])


def test_keys_uniform_range() -> None:
    values = keys(100).uniform((100, 100))
    assert torch.all((values >= 0) & (values < 1))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_keys_uniform_dtype(dtype: torch.dtype) -> None:
    assert keys().uniform((4,), dtype=dtype).dtype == dtype


def test_keys_normal_and_uniform_are_independent() -> None:
    assert not torch.equal(keys().normal((4,)).sigmoid(), keys().uniform((4,)))


def test_keys_different_keys() -> None:
    assert not torch.equal(Keys((5, 8), torch.arange(4)).uniform((4,)), keys().uniform((4,)))


@pytest.mark.parametrize("shape", [(0,), (0, 3)])
def test_keys_no_example(shape: tuple[int, ...]) -> None:
    assert keys(0).uniform(shape).shape == shape


def test_keys_no_value() -> None:
    assert keys().normal((4, 0)).shape == (4, 0)


def test_keys_device() -> None:
    assert keys().device == torch.device("cpu")


def test_keys_fork_is_independent() -> None:
    assert not torch.equal(keys().fork("a").uniform((4,)), keys().fork("b").uniform((4,)))


def test_keys_fork_is_deterministic() -> None:
    assert objects_are_equal(keys().fork("a").uniform((4,)), keys().fork("a").uniform((4,)))


def test_keys_fork_is_kept() -> None:
    noise = keys(loop=True)
    assert noise.fork("a") is noise.fork("a")


@pytest.mark.parametrize("num_examples", [0, 3])
def test_keys_per_example_incorrect_shape(num_examples: int) -> None:
    with pytest.raises(ValueError, match=r"cannot be split"):
        keys(num_examples).uniform((4,))


def test_keys_per_example() -> None:
    assert keys(2)._per_example((4, 3)) == 6


def test_keys_reserve_outside_a_loop() -> None:
    noise = keys()
    noise._reserve(0, 3)
    assert noise._reserve(0, 3) == 0


def test_keys_reserve_in_a_loop() -> None:
    noise = keys(loop=True)
    noise._reserve(0, 3)
    assert noise._reserve(0, 3) == 3


def test_keys_draw() -> None:
    assert objects_are_equal(keys()._draw(0, (4,), torch.float32), keys().uniform((4,)))


def test_keys_fill() -> None:
    assert objects_are_equal(keys()._fill(0, 3, 5, torch.float32), keys().uniform((4, 8))[:, 3:])


##########################
#     Tests for Site     #
##########################


def test_keys_site() -> None:
    assert isinstance(keys().site((4,)), Site)


def test_site_elements_do_not_depend_on_the_others() -> None:
    site = keys().site((4, 3))
    every = site.uniforms(torch.arange(12), attempt=2, num=3)
    assert objects_are_equal(site.uniforms(torch.tensor([7]), attempt=2, num=3), every[:, 7:8])


def test_site_examples_do_not_depend_on_the_others() -> None:
    alone = Keys((5, 7), torch.tensor([2])).site((1, 3))
    every = keys().site((4, 3)).uniforms(torch.arange(12), attempt=0, num=1)
    assert objects_are_equal(alone.uniforms(torch.arange(3), attempt=0, num=1), every[:, 6:9])


def test_site_attempts_are_independent() -> None:
    site = keys().site((4,))
    elements = torch.arange(4)
    assert not torch.equal(
        site.uniforms(elements, attempt=0, num=4), site.uniforms(elements, attempt=1, num=4)
    )


def test_site_in_a_loop_moves() -> None:
    loop = keys(loop=True)
    first = loop.site((4,)).uniforms(torch.arange(4), attempt=0, num=1)
    second = loop.site((4,)).uniforms(torch.arange(4), attempt=0, num=1)
    assert not torch.equal(first, second)


#############################
#     Tests for helpers     #
#############################


@pytest.mark.parametrize(
    ("value", "expected"), [(0, 0), (2**63 - 1, 2**63 - 1), (2**63, -(2**63)), (2**64 - 1, -1)]
)
def test_signed(value: int, expected: int) -> None:
    assert _signed(value) == expected


@pytest.mark.parametrize(
    ("dtype", "bits"), [(torch.float16, 11), (torch.float32, 24), (torch.float64, 53)]
)
def test_num_bits(dtype: torch.dtype, bits: int) -> None:
    assert _num_bits(dtype) == bits


@pytest.mark.parametrize(("bits", "size"), [(24, 4), (53, 2)])
def test_to_uniform_shape(bits: int, size: int) -> None:
    words = (torch.zeros(2, 3, dtype=torch.long), torch.zeros(2, 3, dtype=torch.long))
    assert _to_uniform(words, bits, torch.float64).shape == (2, 3 * size)


def test_to_uniform_largest_value() -> None:
    words = (torch.tensor([[-1]]), torch.tensor([[-1]]))
    assert _to_uniform(words, 53, torch.float64).tolist() == [[1.0 - 2.0**-53] * 2]


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_box_muller_zero(dtype: torch.dtype) -> None:
    out = _box_muller(torch.zeros(2, 4, dtype=dtype))
    assert objects_are_equal(out, torch.zeros(2, 4, dtype=dtype))


@pytest.mark.parametrize(("device", "dtype"), [("cpu", torch.float64), ("mps", torch.float32)])
def test_sampling_dtype(device: str, dtype: torch.dtype) -> None:
    assert sampling_dtype(torch.device(device)) == dtype


################################
#     Tests for fill_noise     #
################################


def test_threefry_key_of_each_counter() -> None:
    counters = torch.arange(2)
    keys = torch.tensor([[1, -3], [2, 4]])
    first = threefry(counters, counters, keys)[0]
    expected = [
        threefry(counters[i : i + 1], counters[i : i + 1], (key, other))[0].item()
        for i, (key, other) in enumerate([(1, 2), (-3, 4)])
    ]
    assert first.tolist() == expected


@pytest.mark.parametrize("kind", ["uniform", "normal"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("count", [0, 1, 5])
def test_fill_noise(kind: str, dtype: torch.dtype, count: int) -> None:
    indices = torch.tensor([3, 0])
    other = NoiseRequest((5, 6), indices, "uniform", 3, dtype)
    values = fill_noise([NoiseRequest((1, 2), indices, kind, count, dtype), other])[0]
    expected = getattr(Keys((1, 2), indices), kind)((2, count), dtype=dtype)
    assert objects_are_equal(values, expected)


def test_fill_noise_empty() -> None:
    assert fill_noise([]) == []


def test_fill_group() -> None:
    indices = torch.arange(2)
    (values,) = _fill_group(
        [NoiseRequest((1, 2), indices, "normal", 3, torch.float32)],
        torch.float32,
        torch.device("cpu"),
    )
    assert objects_are_equal(values, Keys((1, 2), indices).normal((2, 3)))


def test_keys_prefetch_is_used_once() -> None:
    keys = Keys((1, 2), torch.arange(2))
    keys.prefetch(
        NoiseRequest((1, 2), torch.arange(2), "uniform", 1, torch.float32), torch.zeros(2, 1)
    )
    keys.uniform((2,))
    assert objects_are_equal(keys.uniform((2,)), Keys((1, 2), torch.arange(2)).uniform((2,)))


def test_keys_prefetch_of_other_shape() -> None:
    keys = Keys((1, 2), torch.arange(2))
    keys.prefetch(
        NoiseRequest((1, 2), torch.arange(2), "uniform", 1, torch.float32), torch.zeros(2, 1)
    )
    assert objects_are_equal(keys.uniform((2, 2)), Keys((1, 2), torch.arange(2)).uniform((2, 2)))


###########################
#     Tests for tasks     #
###########################


def test_task_keys() -> None:
    assert _task_keys((3, 5), torch.tensor([0, 2])).tolist() == [[3, 3], [5, 7]]


def test_keys_task_0_is_the_default() -> None:
    indices = torch.arange(3)
    keys = Keys((1, 2), indices, tasks=torch.zeros(3, dtype=torch.long))
    assert objects_are_equal(keys.uniform((3, 4)), Keys((1, 2), indices).uniform((3, 4)))


def test_keys_of_another_task() -> None:
    keys = Keys((1, 2), torch.arange(3), tasks=torch.ones(3, dtype=torch.long))
    assert not torch.equal(keys.uniform((3,)), Keys((1, 2), torch.arange(3)).uniform((3,)))


def test_keys_fork_keeps_the_tasks() -> None:
    tasks = torch.ones(3, dtype=torch.long)
    keys = Keys((1, 2), torch.arange(3), tasks=tasks)
    assert keys.fork("a")._tasks is tasks


def test_site_of_task() -> None:
    indices = torch.zeros(2, dtype=torch.long)
    both = Keys((1, 2), indices, tasks=torch.tensor([0, 1])).site((2,))
    second = Keys((1, 2), indices[:1], tasks=torch.tensor([1])).site((1,))
    assert objects_are_equal(
        both.uniforms(torch.tensor([1]), attempt=0, num=1),
        second.uniforms(torch.tensor([0]), attempt=0, num=1),
    )


@pytest.mark.parametrize("kind", ["uniform", "normal"])
def test_fill_noise_of_tasks(kind: str) -> None:
    indices, tasks = torch.tensor([0, 1]), torch.tensor([4, 7])
    other = NoiseRequest((5, 6), indices, "uniform", 3, torch.float32)
    request = NoiseRequest((1, 2), indices, kind, 3, torch.float32, tasks)
    values = fill_noise([request, other])[0]
    expected = getattr(Keys((1, 2), indices, tasks=tasks), kind)((2, 3))
    assert objects_are_equal(values, expected)

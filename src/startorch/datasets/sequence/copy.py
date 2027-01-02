r"""Contain the copy, reverse and sorting tasks."""

from __future__ import annotations

__all__ = ["copy", "copy_tokens", "reverse", "sort_task"]

import torch
from coola.validation import validate_ge, validate_int

from startorch import constants as ct
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.datasets.sequence.utils import check_length, draw_lengths
from startorch.laws import Integer, Uniform
from startorch.ops import Cast, Select
from startorch.utils.mask import make_mask

# the tokens that are not symbols
_BLANK = 0
_DELIMITER = 1
_NUM_SPECIAL = 2


def _infer_copy_tokens(*_variables: Var, num_symbols: int, **_: object) -> Var:
    r"""Describe the output of ``copy_tokens``.

    Returns:
        The description of the tokens of a step.
    """
    return Var("int", (3,), categories=num_symbols + _NUM_SPECIAL)


@op(infer=_infer_copy_tokens, axis="time")
def copy_tokens(
    symbols: torch.Tensor,
    fraction: torch.Tensor,
    *,
    num_symbols: int,
    min_length: int | None,
    answer: str,
) -> torch.Tensor:
    r"""Make the input, the target and the
    padding mask of the copy tasks.

    The inputs are the symbols, of shape ``(num_examples, length)``, and
    values uniform in ``[0, 1)`` of the same shape, whose first column
    gives the number of symbols of each sequence. The output has the
    shape ``(num_examples, length, 3)``: input, target and mask.

    Args:
        symbols: The values described above.
        fraction: The values described above.
        num_symbols: The number of symbols.
        min_length: ``None`` or the minimum number of symbols.
        answer: The order of the symbols of the target: ``'copy'``,
            ``'reverse'`` or ``'sort'``.

    Returns:
        The tokens.

    Example usage:

    ```pycon

    >>> from functools import partial
    >>> import torch
    >>> from startorch.datasets.sequence.copy import copy_tokens
    >>> op = partial(copy_tokens.apply, num_symbols=8, min_length=None, answer="reverse")
    >>> op(torch.tensor([[5, 6, 7]]), torch.zeros(1, 3))[..., 1]
    tensor([[0, 0, 5]])

    ```
    """
    batch_size, length = symbols.shape
    check_length(length, 2 * (min_length or 1) + 1)
    max_length = (length - 1) // 2
    min_length = max_length if min_length is None else min_length
    symbols = symbols[:, :max_length]
    lengths = draw_lengths(fraction[:, 0], min_length, max_length).unsqueeze(1)
    steps = torch.arange(length, device=symbols.device).expand(batch_size, length)
    padded = torch.nn.functional.pad(symbols, (0, length - max_length), value=_BLANK)
    tokens = torch.where(steps < lengths, padded, _BLANK)
    tokens = torch.where(steps == lengths, _DELIMITER, tokens)
    values = torch.nn.functional.pad(
        _make_answer(symbols, lengths, num_symbols=num_symbols, answer=answer),
        (0, length - max_length),
        value=_BLANK,
    )
    # the step of the symbol to give at each step
    source = steps - lengths - 1
    repeated = (source >= 0) & (source < lengths)
    target = torch.where(repeated, values.gather(1, source.clamp(min=0)), _BLANK)
    mask = make_mask(2 * lengths.squeeze(1) + 1, length).long()
    return torch.stack([tokens, target, mask], dim=-1)


def _make_answer(
    symbols: torch.Tensor, lengths: torch.Tensor, *, num_symbols: int, answer: str
) -> torch.Tensor:
    r"""Make the symbols that the model has to give.

    Args:
        symbols: The symbols, of shape ``(batch_size, max_length)``.
        lengths: The number of symbols of each sequence, of shape
            ``(batch_size, 1)``.
        num_symbols: The number of symbols.
        answer: The order: ``'copy'``, ``'reverse'`` or ``'sort'``.

    Returns:
        The answer, of the shape of ``symbols``. Only the first
            ``lengths`` values of a row are used.
    """
    steps = torch.arange(symbols.shape[1], device=symbols.device)
    if answer == "reverse":
        return symbols.gather(1, (lengths - 1 - steps).clamp(min=0))
    if answer == "sort":
        # the unused symbols are sorted after all the others
        return symbols.masked_fill(steps >= lengths, num_symbols + _NUM_SPECIAL).sort(dim=1).values
    return symbols


def _define_copy(answer: str, *, num_symbols: int, min_length: int | None) -> Model:
    r"""Make a model that reads symbols and gives them back.

    Args:
        answer: The order of the symbols of the target: ``'copy'``,
            ``'reverse'`` or ``'sort'``.
        num_symbols: The number of symbols, at least 1.
        min_length: ``None`` or the minimum number of symbols.

    Returns:
        The model.

    Raises:
        TypeError: if ``num_symbols`` or ``min_length`` is not an
            integer.
        ValueError: if ``num_symbols`` or ``min_length`` is lower than
            1.
    """
    validate_int(num_symbols, name="num_symbols")
    validate_ge(num_symbols, 1, name="num_symbols")
    if min_length is not None:
        validate_int(min_length, name="min_length")
        validate_ge(min_length, 1, name="min_length")
        min_length = int(min_length)
    num_symbols = int(num_symbols)
    variables = {
        "symbols": Integer(_NUM_SPECIAL, num_symbols + _NUM_SPECIAL, axes="time"),
        "fraction": Uniform(axes="time"),
        "tokens": copy_tokens(
            "symbols", "fraction", num_symbols=num_symbols, min_length=min_length, answer=answer
        ),
        ct.INPUT: Select(0)("tokens"),
        ct.TARGET: Select(1)("tokens"),
    }
    outputs = [ct.INPUT, ct.TARGET]
    roles = {ct.INPUT: "input", ct.TARGET: "target"}
    if min_length is not None:
        variables[ct.TIME_MASK] = Cast("bool")(Select(2)("tokens"))
        outputs.append(ct.TIME_MASK)
        roles[ct.TIME_MASK] = "input"
    return Model(variables, outputs=outputs, roles=roles)


@recipe(difficulty=("num_symbols",), budget_ms=5.0, defaults={"time": 100})
def copy(*, num_symbols: int = 8, min_length: int | None = None) -> Model:
    r"""Implement the copy task: a model reads symbols, then a delimiter,
    and has to repeat the symbols.

    A sequence of ``n`` symbols uses ``2n + 1`` steps:

    - ``input`` is the symbols, the delimiter, then ``n`` blanks;
    - ``target`` is ``n + 1`` blanks, then the symbols.

    The token 0 is the blank, the token 1 is the delimiter and the
    symbols are uniform in ``[2, num_symbols + 2)``. A batch needs
    ``length >= 3``, and ``n`` is at most ``(length - 1) // 2``. The
    steps after the sequence are blanks.

    Difficulty: ``num_symbols``, and the length of the sequences.

    Args:
        num_symbols: The number of symbols, at least 1.
        min_length: ``None`` means that all the sequences have the
            largest number of symbols. Otherwise ``n`` is uniform
            between ``min_length`` and the largest number for each
            sequence, and the padding mask ``mask``, ``True`` on the
            ``2n + 1`` steps of the sequence, is added.

    Raises:
        TypeError: if ``num_symbols`` or ``min_length`` is not an
            integer.
        ValueError: if ``num_symbols`` or ``min_length`` is lower than
            1, or at sampling if ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import copy
    >>> copy(num_symbols=8).sample(2, sizes={"time": 7}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """
    return _define_copy("copy", num_symbols=num_symbols, min_length=min_length)


@recipe(difficulty=("num_symbols",), budget_ms=5.0, defaults={"time": 100})
def reverse(*, num_symbols: int = 8, min_length: int | None = None) -> Model:
    r"""Implement the reverse task: a model reads symbols, then a
    delimiter, and has to give the symbols from the last one to the
    first one.

    The sequences and the tokens are those of ``copy``, with the symbols
    of the target in reverse order.

    Difficulty: ``num_symbols``, and the length of the sequences.

    Args:
        num_symbols: The number of symbols, at least 1.
        min_length: ``None`` or the minimum number of symbols of a
            sequence, as for ``copy``.

    Raises:
        TypeError: if ``num_symbols`` or ``min_length`` is not an
            integer.
        ValueError: if ``num_symbols`` or ``min_length`` is lower than
            1, or at sampling if ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import reverse
    >>> reverse(num_symbols=8).sample(2, sizes={"time": 7}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """
    return _define_copy("reverse", num_symbols=num_symbols, min_length=min_length)


@recipe(difficulty=("num_symbols",), budget_ms=5.0, defaults={"time": 100})
def sort_task(*, num_symbols: int = 8, min_length: int | None = None) -> Model:
    r"""Implement the sorting task: a model reads symbols, then a
    delimiter, and has to give the symbols in increasing order.

    The sequences and the tokens are those of ``copy``, with the symbols
    of the target sorted.

    Difficulty: ``num_symbols``, and the length of the sequences.

    Args:
        num_symbols: The number of symbols, at least 1.
        min_length: ``None`` or the minimum number of symbols of a
            sequence, as for ``copy``.

    Raises:
        TypeError: if ``num_symbols`` or ``min_length`` is not an
            integer.
        ValueError: if ``num_symbols`` or ``min_length`` is lower than
            1, or at sampling if ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import sort_task
    >>> sort_task(num_symbols=8).sample(2, sizes={"time": 7}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """
    return _define_copy("sort", num_symbols=num_symbols, min_length=min_length)

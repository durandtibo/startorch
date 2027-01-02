r"""Contain the vocabulary shared by several sequence tasks."""

from __future__ import annotations

__all__ = ["offset_tokens", "share_vocabulary"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_isinstance

from startorch import constants as ct
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var

if TYPE_CHECKING:
    from collections.abc import Mapping


def _infer_offset_tokens(*variables: Var, num_tokens: int, **_: object) -> Var:
    r"""Describe the output of ``offset_tokens``.

    Returns:
        The description of the tokens.
    """
    return Var("int", variables[0].shape, categories=num_tokens)


@op(infer=_infer_offset_tokens)
def offset_tokens(tokens: torch.Tensor, *, offset: int, num_tokens: int) -> torch.Tensor:
    r"""Move the tokens of a task into a shared vocabulary.

    Args:
        tokens: The tokens of the task.
        offset: The number added to the tokens other than the blank 0.
        num_tokens: The size of the shared vocabulary.

    Returns:
        The tokens.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.vocabulary import offset_tokens
    >>> offset_tokens.apply(torch.tensor([0, 1, 2]), offset=10, num_tokens=13)
    tensor([ 0, 11, 12])

    ```
    """
    del num_tokens  # only describes the output
    return torch.where(tokens == 0, 0, tokens + offset)


def share_vocabulary(models: Mapping[str, Model]) -> dict[str, Model]:
    r"""Give sequence tasks a shared vocabulary, to mix them in one
    training.

    The token 0 stays the blank of all the tasks. The other tokens of
    each task, in ``'input'`` and ``'target'``, follow the ones of the
    previous tasks, in the order of ``models``.

    Args:
        models: The tasks, by name, whose ``'input'`` and ``'target'``
            are tokens.

    Returns:
        The tasks with the shared vocabulary, whose size is the number of
            categories of their ``'input'`` and ``'target'``.

    Raises:
        TypeError: if a task is not a model.
        ValueError: if the ``'input'`` or the ``'target'`` of a task is
            not made of tokens.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import copy, share_vocabulary, stack_operations
    >>> tasks = share_vocabulary({"copy": copy(num_symbols=4), "stack": stack_operations(num_symbols=3)})
    >>> tasks["stack"].schema["input"].categories
    10

    ```
    """
    sizes = []
    for name, model in models.items():
        validate_isinstance(model, Model, name=name)
        categories = [
            count
            for key in (ct.INPUT, ct.TARGET)
            if key in model.schema and (count := model.schema[key].categories) is not None
        ]
        if len(categories) != 2:
            msg = f"The 'input' and the 'target' of the task {name!r} have to be tokens"
            raise ValueError(msg)
        sizes.append(max(categories))
    # the blank is shared
    num_tokens = 1 + sum(size - 1 for size in sizes)
    offset, shared = 0, {}
    for (name, model), size in zip(models.items(), sizes, strict=True):
        shared[name] = model.update(
            **{
                key: offset_tokens(key, offset=offset, num_tokens=num_tokens)
                for key in (ct.INPUT, ct.TARGET)
            }
        )
        offset += size - 1
    return shared

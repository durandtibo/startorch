r"""Contain the implementation of a base class to easily wrap a sequence
generator into another sequence generator."""

from __future__ import annotations

__all__ = ["BaseWrapperSequenceGenerator"]


from startorch.sequence.base import (
    BaseSequenceGenerator,
)


class BaseWrapperSequenceGenerator(BaseSequenceGenerator):
    r"""Define a base class to easily wrap a sequence generator.

    Note:
        It is possible to wrap a sequence generator into another
        sequence generator without using this base class. This class
        makes it more convenient and reduce duplicate code.

    Args:
        generator: The sequence generator or its
            configuration.
    """

    def __init__(self, generator: BaseSequenceGenerator | dict) -> None:
        super().__init__()
        self._generator = BaseSequenceGenerator.resolve(generator)

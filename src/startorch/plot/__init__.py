r"""Contain functions to plot the generated data with ``matplotlib``.

The names are imported when they are used, so ``matplotlib`` is not
imported when this package is imported.
"""

from __future__ import annotations

__all__ = ["hist_feature", "hist_sequence", "plot_sequence"]

from typing import TYPE_CHECKING

from coola.utils.imports import lazy_exports

if TYPE_CHECKING:
    from startorch.plot.feature import hist_feature
    from startorch.plot.sequence import hist_sequence, plot_sequence
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "hist_feature": "startorch.plot.feature",
            "hist_sequence": "startorch.plot.sequence",
            "plot_sequence": "startorch.plot.sequence",
        },
        globals(),
    )

r"""Contain the samplers by rejection and by inversion, whose draws have
addresses, see ``startorch.core.keys``.

Each element is sampled with its own attempts, so its value does not
depend on the other elements.
"""

from __future__ import annotations

__all__ = ["binomial", "log_standard_gamma", "poisson"]

import math
from typing import TYPE_CHECKING

import torch

from startorch.core.keys import sampling_dtype

if TYPE_CHECKING:
    from collections.abc import Callable

    from startorch.core.keys import Keys, Site

# the mean from which the transformed rejection methods apply
_LARGE_MEAN = 10.0
# the number of values that the inversion tries at once, and the mean above which it does
_BLOCK = 8
_BLOCK_MEAN = 4.0


def log_standard_gamma(concentration: torch.Tensor, keys: Keys) -> torch.Tensor:
    r"""Draw the logarithms of values of the gamma law of rate 1, with the
    method of Marsaglia and Tsang (2000).

    The logarithm does not underflow for small concentrations.

    Args:
        concentration: The concentrations, greater than 0, of the shape
            of the values.
        keys: The noise.

    Returns:
        The logarithms of the values, of the data type of
            ``concentration``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.keys import Keys
    >>> from startorch.laws.samplers import log_standard_gamma
    >>> keys = Keys((1, 2), torch.arange(3))
    >>> log_standard_gamma(torch.full((3,), 2.0), keys).exp().shape
    torch.Size([3])

    ```
    """
    alpha = concentration.to(sampling_dtype(concentration.device)).reshape(-1)
    small = alpha < 1
    d = torch.where(small, alpha + 1, alpha) - 1.0 / 3.0
    c = (9.0 * d).rsqrt()

    def attempt(
        site: Site, pending: torch.Tensor, number: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u1, u2, u3, u4 = site.uniforms(pending, attempt=number, num=4)
        # a normal value from the transform of Box and Muller
        x = (-2.0 * torch.log1p(-u1)).sqrt() * torch.cos(2.0 * math.pi * u2)
        t = 1.0 + c[pending] * x
        v = t * t * t
        shift = d[pending]
        accept = (v > 0) & (torch.log1p(-u3) < 0.5 * x * x + shift * (1 - v + v.log()))
        value = shift.log() + v.log()
        # a concentration lower than 1 is boosted by a power of a uniform value
        boost = torch.log1p(-u4) / alpha[pending]
        return torch.where(small[pending], value + boost, value), accept

    values = _reject(keys.site(concentration.shape), alpha, attempt)
    return values.reshape(concentration.shape).to(concentration.dtype)


def poisson(rate: torch.Tensor, keys: Keys) -> torch.Tensor:
    r"""Draw values of the Poisson law: by inversion for a rate lower
    than 10, otherwise by the transformed rejection PTRS of Hörmann
    (1993).

    Args:
        rate: The rates, at least 0, of the shape of the values.
        keys: The noise.

    Returns:
        The values, ``int64``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.keys import Keys
    >>> from startorch.laws.samplers import poisson
    >>> poisson(torch.zeros(3), Keys((1, 2), torch.arange(3)))
    tensor([0, 0, 0])

    ```
    """
    lam = rate.to(sampling_dtype(rate.device)).reshape(-1)
    large = lam >= _LARGE_MEAN
    values = torch.zeros_like(lam)
    if not large.all():
        uniform = keys.uniform(rate.shape, dtype=sampling_dtype(keys.device)).reshape(-1)
        small = (~large).nonzero().squeeze(1)
        mean = lam[small]
        values[small] = _invert(
            uniform[small],
            (-mean).exp(),
            lambda k, i: mean[i] / k,
            block=_block_size(mean),
        )

    b = 0.931 + 2.53 * lam.sqrt()
    a = -0.059 + 0.02483 * b
    inv_alpha = 1.1239 + 1.1328 / (b - 3.4)
    v_r = 0.9277 - 3.6224 / (b - 2.0)
    log_lam = lam.log()

    def attempt(
        site: Site, pending: torch.Tensor, number: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u, v = site.uniforms(pending, attempt=number, num=2)
        u = u - 0.5
        us = 0.5 - u.abs()
        ai, bi = a[pending], b[pending]
        k = torch.floor((2.0 * ai / us + bi) * u + lam[pending] + 0.43)
        squeeze = (us >= 0.07) & (v <= v_r[pending])
        exact = (v * inv_alpha[pending] / (ai / (us * us) + bi)).log() <= (
            k * log_lam[pending] - lam[pending] - torch.lgamma(k + 1.0)
        )
        accept = squeeze | ((k >= 0) & ~((us < 0.013) & (v > us)) & exact)
        return k, accept

    if large.any():
        values = _reject(keys.site(rate.shape), values, attempt, pending=large)
    return values.reshape(rate.shape).long()


def binomial(num_trials: torch.Tensor, prob: torch.Tensor, keys: Keys) -> torch.Tensor:
    r"""Draw values of the binomial law: by inversion if the mean of the
    rarest outcome is lower than 10, otherwise by the transformed
    rejection BTRS of Hörmann (1993).

    Args:
        num_trials: The numbers of trials, at least 0, of the shape of
            the values.
        prob: The probabilities of success, of the same shape.
        keys: The noise.

    Returns:
        The values, ``int64``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.keys import Keys
    >>> from startorch.laws.samplers import binomial
    >>> binomial(torch.full((3,), 5.0), torch.ones(3), Keys((1, 2), torch.arange(3)))
    tensor([5, 5, 5])

    ```
    """
    n = num_trials.to(sampling_dtype(prob.device)).reshape(-1)
    p = prob.to(sampling_dtype(prob.device)).reshape(-1)
    flipped = p > 0.5
    q = torch.where(flipped, 1.0 - p, p)
    large = n * q >= _LARGE_MEAN
    values = torch.zeros_like(n)
    if not large.all():
        uniform = keys.uniform(prob.shape, dtype=sampling_dtype(keys.device)).reshape(-1)
        small = (~large).nonzero().squeeze(1)
        trials, success = n[small], q[small]
        odds = success / (1.0 - success)
        values[small] = _invert(
            uniform[small],
            (trials * torch.log1p(-success)).exp(),
            lambda k, i: (trials[i] - k + 1.0).clamp(min=0) / k * odds[i],
            block=_block_size(trials * success),
        )

    spq = (n * q * (1.0 - q)).sqrt()
    b = 1.15 + 2.53 * spq
    a = -0.0873 + 0.0248 * b + 0.01 * q
    center = n * q + 0.5
    v_r = 0.92 - 4.2 / b
    alpha = (2.83 + 5.1 / b) * spq
    log_odds = (q / (1.0 - q)).log()
    mode = torch.floor((n + 1.0) * q)
    peak = torch.lgamma(mode + 1.0) + torch.lgamma(n - mode + 1.0)

    def attempt(
        site: Site, pending: torch.Tensor, number: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u, v = site.uniforms(pending, attempt=number, num=2)
        u = u - 0.5
        us = 0.5 - u.abs()
        ai, bi, trials = a[pending], b[pending], n[pending]
        k = torch.floor((2.0 * ai / us + bi) * u + center[pending])
        squeeze = (us >= 0.07) & (v <= v_r[pending])
        exact = (v * alpha[pending] / (ai / (us * us) + bi)).log() <= (
            peak[pending]
            - torch.lgamma(k + 1.0)
            - torch.lgamma(trials - k + 1.0)
            + (k - mode[pending]) * log_odds[pending]
        )
        accept = (k >= 0) & (k <= trials) & (squeeze | exact)
        return k, accept

    if large.any():
        values = _reject(keys.site(prob.shape), values, attempt, pending=large)
    values = torch.where(flipped, n - values, values)
    return values.reshape(prob.shape).long()


def _block_size(means: torch.Tensor) -> int:
    r"""Choose the number of values that the inversion tries at once.

    A block costs more than one value, so it is only used when most
    searches are long.

    Args:
        means: The means of the laws that are inverted, not empty.

    Returns:
        ``1`` if all the means are at most ``_BLOCK_MEAN``, otherwise
            ``_BLOCK``.
    """
    return _BLOCK if means.max() > _BLOCK_MEAN else 1


def _invert(
    uniform: torch.Tensor,
    first: torch.Tensor,
    ratio: Callable[[int | torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    block: int = 1,
) -> torch.Tensor:
    r"""Invert the distribution function of laws on the natural numbers
    by a search from 0.

    Args:
        uniform: A uniform value for each element.
        first: The probability of 0 of each element.
        ratio: The function that gives the ratio of the probability of
            ``k`` and of ``k - 1`` of some elements, from ``k`` and
            their indices. With a block, ``k`` is a tensor of shape
            ``(block,)``, the indices have the shape ``(num, 1)`` and
            the result the shape ``(num, block)``.
        block: The number of values tried at once. It does not change
            the result.

    Returns:
        The smallest value whose distribution function is greater than
            the uniform value.
    """
    values = torch.zeros_like(uniform)
    mass, total = first.clone(), first.clone()
    pending = (uniform >= total).nonzero().squeeze(1)
    k = 0
    while block > 1 and pending.numel():
        steps = torch.arange(k + 1, k + block + 1, dtype=uniform.dtype, device=uniform.device)
        # the products and the sums are made in the order of the search one by one
        masses = torch.cat([mass[pending, None], ratio(steps, pending[:, None])], dim=1).cumprod(
            dim=1
        )[:, 1:]
        totals = torch.cat([total[pending, None], masses], dim=1).cumsum(dim=1)[:, 1:]
        stop = (uniform[pending, None] < totals) | (masses <= 0)
        found = stop.any(dim=1)
        offset = torch.where(found, stop.int().argmax(dim=1), block - 1)
        values[pending] = (k + 1 + offset).to(values.dtype)
        mass[pending], total[pending] = masses[:, -1], totals[:, -1]
        pending = pending[~found]
        k += block
    while pending.numel():
        k += 1
        mass[pending] *= ratio(k, pending)
        total[pending] += mass[pending]
        values[pending] = k
        # a null mass is the end of the support, up to the rounding of the total
        pending = pending[(uniform[pending] >= total[pending]) & (mass[pending] > 0)]
    return values


def _reject(
    site: Site,
    values: torch.Tensor,
    attempt: Callable[[Site, torch.Tensor, int], tuple[torch.Tensor, torch.Tensor]],
    *,
    pending: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Sample elements by rejection.

    Args:
        site: The noise of the attempts.
        values: The values of the elements that are not pending, flat.
        attempt: The function that proposes a value for some elements and
            tells which ones are accepted.
        pending: The flags of the elements to sample. ``None`` means all.

    Returns:
        A new tensor with the accepted values.
    """
    values = values.clone()
    indices = (
        torch.arange(values.numel(), device=values.device)
        if pending is None
        else pending.nonzero().squeeze(1)
    )
    number = 0
    while indices.numel():
        proposal, accept = attempt(site, indices, number)
        values[indices[accept]] = proposal[accept]
        indices = indices[~accept]
        number += 1
    return values

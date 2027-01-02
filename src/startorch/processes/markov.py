r"""Contain the Markov chain."""

from __future__ import annotations

__all__ = ["BirthDeathProcess", "ContinuousTimeMarkov", "Markov"]

import math
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_ge, validate_gt, validate_int
from typing_extensions import override

from startorch.core.expr import Constant, Expr, as_expr, check_in_categories
from startorch.core.var import Var
from startorch.utils.mask import apply_masks
from startorch.utils.mixture import rescale_weights, to_probabilities
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import validate_all_finite, validate_ndim, validate_size

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.density import DensityInputs
    from startorch.core.expr import Context
    from startorch.core.stream import Stream


class Markov(Expr):
    r"""Implement a Markov chain: the values are the states.

    It is not a ``Scan``: a dedicated loop is many times faster.

    Args:
        transition: The weights of the transitions, of shape
            ``(num_states, num_states)``: ``transition[i, j]`` is the
            weight of the state ``j`` after the state ``i``. It can be an
            expression, drawn for each example.
        init: The weights of the first state, of shape
            ``(num_states,)``. ``None`` means the same weight.
        num_states: The number of states, required if ``transition`` is
            not a tensor or nested lists.
        shape: The event shape of the values of a step, one independent
            chain for each element.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if ``num_states`` is missing or the shapes do not
            match it, or the weights are not valid.

    Example usage:

    ```pycon

    >>> from startorch.processes import Markov
    >>> Markov([[0.0, 1.0], [1.0, 0.0]], init=[1.0, 0.0]).sample(1, sizes={"time": 4})
    tensor([[0, 1, 0, 1]])

    ```
    """

    def __init__(
        self,
        transition: torch.Tensor | Sequence | Expr | str | dict,
        *,
        init: torch.Tensor | Sequence | Expr | str | dict | None = None,
        num_states: int | None = None,
        shape: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        transition = as_expr(transition)
        if num_states is None:
            if not isinstance(transition, Constant) or transition.tensor.ndim != 2:
                msg = "`num_states` is required if `transition` is not a matrix"
                raise ValueError(msg)
            num_states = transition.tensor.shape[0]
        validate_int(num_states, name="num_states")
        validate_ge(num_states, 1, name="num_states")
        init = None if init is None else as_expr(init)
        _validate_weights(transition, (num_states, num_states), "transition")
        if init is not None:
            _validate_weights(init, (num_states,), "init")
        self._transition = transition
        self._init = init
        self._num_states = int(num_states)
        self._shape = validate_size(shape, name="shape")

    @property
    @override
    def draws(self) -> bool:
        return True

    @property
    @override
    def inputs(self) -> dict[str, Expr]:
        inputs = {"transition": self._transition}
        if self._init is not None:
            inputs["init"] = self._init
        return inputs

    @override
    def _get_repr_args(self) -> dict[str, object]:
        args = super()._get_repr_args()
        args.setdefault("init", None)
        return args | {"num_states": self._num_states, "shape": self._shape}

    @property
    @override
    def axis(self) -> str | None:
        return "time"

    @override
    def log_density(self, value: torch.Tensor, inputs: DensityInputs) -> torch.Tensor:
        batch_size, length, n = len(value), value.shape[1], self._num_states
        check_in_categories(value, n)
        states = value.reshape(batch_size, length, math.prod(self._shape))
        num_chains = states.shape[2]
        init, transition = self.chain_parameters(inputs)
        if not length:
            return init.new_zeros(batch_size)
        first = init.gather(1, states[:, 0])
        rows = transition.reshape(batch_size, n * n).unsqueeze(1).expand(-1, length - 1, -1)
        after = rows.gather(2, states[:, :-1] * n + states[:, 1:])
        probabilities = torch.cat([first.reshape(batch_size, 1, num_chains), after], dim=1)
        density = probabilities.log().sum(dim=2)
        return apply_masks(density, ("time",), inputs.context.masks).sum(dim=1)

    @override
    def chain_parameters(self, inputs: DensityInputs) -> tuple[torch.Tensor, torch.Tensor]:
        for key in self.inputs:
            if inputs.is_random(key):
                msg = (
                    f"{inputs.name!r} has no density: its parameter {key!r} is random and is "
                    "not a variable of the model"
                )
                raise NotImplementedError(msg)
        # the probabilities of the rows, from the same cumulative ones as the samples
        transition = _make_probabilities(inputs.value("transition"), "transition")
        init = (
            inputs.value("init")
            if self._init is not None
            else torch.ones(len(transition), self._num_states, device=transition.device)
        )
        return _make_probabilities(init, "init"), transition

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        n = self._num_states
        for name, var in variables.items():
            expected = (n, n) if name == "transition" else (n,)
            if var.shape != expected or var.axes:
                msg = f"`{name}` has to have the event shape {expected} (received {var.shape})"
                raise ValueError(msg)
        return Var("int", self._shape, axes=("time",), categories=n)

    @override
    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        length = context.length
        if length is None:
            msg = "The size of the 'time' axis is required, see `sizes`"
            raise ValueError(msg)
        batch_size, n = context.num_examples, self._num_states
        num_chains = math.prod(self._shape)
        device = context.device
        transition = _make_cdf(values["transition"], "transition")
        init = values.get("init")
        init = torch.ones(batch_size, n, device=device) if init is None else init
        rows = _make_cdf(init, "init").unsqueeze(1).expand(batch_size, num_chains, n).contiguous()
        # one row per step: a shorter chain is the start of a longer one
        uniform = context.keys(stream).uniform((batch_size, length, num_chains))
        uniform = uniform.movedim(0, 1).unsqueeze(-1).contiguous()
        states = torch.empty(batch_size, length, num_chains, dtype=torch.long, device=device)
        for t in range(length):
            # the first state whose cumulative probability is greater than the uniform value
            state = torch.searchsorted(rows, uniform[t], right=True)
            states[:, t] = state.squeeze(2)
            rows = transition.gather(1, state.expand(batch_size, num_chains, n))
        return states.reshape(batch_size, length, *self._shape)


class ContinuousTimeMarkov(Markov):
    r"""Implement a Markov chain in continuous time, observed every
    ``dt``: the values are the states.

    The states at the observation times are a Markov chain of transition
    matrix ``exp(rates * dt)``, so the sampling and the densities are
    exact. The state at the first step is drawn from ``init``.

    Args:
        rates: The rates of the transitions, of shape
            ``(num_states, num_states)``: ``rates[i, j]`` is the rate
            from the state ``i`` to the state ``j``, non-negative. The
            diagonal is ignored.
        dt: The time between two steps, greater than 0.
        init: The weights of the first state, see ``Markov``.
        shape: The event shape of the values of a step.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.processes import ContinuousTimeMarkov
    >>> chain = ContinuousTimeMarkov([[0.0, 2.0], [1.0, 0.0]], dt=0.1)
    >>> chain.sample(4, sizes={"time": 10}, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    def __init__(
        self,
        rates: torch.Tensor | Sequence,
        *,
        dt: float = 1.0,
        init: torch.Tensor | Sequence | Expr | str | dict | None = None,
        shape: tuple[int, ...] = (),
    ) -> None:
        matrix = to_data_tensor(rates)
        validate_ndim(matrix, 2, "rates")
        if matrix.shape[0] != matrix.shape[1]:
            msg = f"`rates` has to be a square matrix (received the shape {tuple(matrix.shape)})"
            raise ValueError(msg)
        validate_finite(dt, name="dt")
        validate_gt(dt, 0, name="dt")
        super().__init__(_transition_matrix(matrix, float(dt)), init=init, shape=shape)
        self._args = {"rates": matrix, "dt": float(dt), "init": init, "shape": self._shape}

    @override
    def _get_repr_args(self) -> dict[str, object]:
        return dict(self._args)


class BirthDeathProcess(ContinuousTimeMarkov):
    r"""Implement a birth and death process on the states
    ``0, ..., num_states - 1``, observed every ``dt``.

    From the state ``i``, the rate to ``i + 1`` is ``birth_rates[i]`` and
    the rate to ``i - 1`` is ``death_rates[i - 1]``. Constant rates give
    the number of customers of a queue with one server and a finite
    capacity.

    Args:
        birth_rates: The rate of a birth in each state but the last one,
            non-negative, of shape ``(num_states - 1,)``.
        death_rates: The rate of a death in each state but the first
            one, non-negative, of shape ``(num_states - 1,)``.
        dt: The time between two steps, greater than 0.
        init: The weights of the first state, see ``Markov``.
        shape: The event shape of the values of a step.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.processes import BirthDeathProcess
    >>> queue = BirthDeathProcess([1.0] * 5, [2.0] * 5, dt=0.5, init=[1, 0, 0, 0, 0, 0])
    >>> queue.sample(4, sizes={"time": 10}, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    def __init__(
        self,
        birth_rates: torch.Tensor | Sequence[float],
        death_rates: torch.Tensor | Sequence[float],
        *,
        dt: float = 1.0,
        init: torch.Tensor | Sequence | Expr | str | dict | None = None,
        shape: tuple[int, ...] = (),
    ) -> None:
        births, deaths = to_data_tensor(birth_rates), to_data_tensor(death_rates)
        validate_ndim(births, 1, "birth_rates")
        validate_ndim(deaths, 1, "death_rates")
        if births.shape != deaths.shape:
            msg = (
                "`birth_rates` and `death_rates` have to have the same length "
                f"(received {births.numel()} and {deaths.numel()})"
            )
            raise ValueError(msg)
        births, deaths = births.float(), deaths.float()
        rates = torch.diag_embed(births, offset=1) + torch.diag_embed(deaths, offset=-1)
        super().__init__(rates, dt=dt, init=init, shape=shape)
        self._args = {
            "birth_rates": births,
            "death_rates": deaths,
            "dt": float(dt),
            "init": init,
            "shape": self._shape,
        }


def _transition_matrix(rates: torch.Tensor, dt: float) -> torch.Tensor:
    r"""Compute the transition matrix of a Markov chain in continuous
    time.

    Args:
        rates: The square matrix of the rates. The diagonal is ignored.
        dt: The time of the transition.

    Returns:
        The matrix ``exp(generator * dt)``, on the CPU.

    Raises:
        ValueError: if a rate is negative or not finite.
    """
    generator = rates.detach().cpu().double().clone()
    generator.fill_diagonal_(0.0)
    validate_all_finite(generator, "rates")
    if (generator < 0).any():
        msg = "All the `rates` values have to be non-negative"
        raise ValueError(msg)
    generator -= torch.diag(generator.sum(dim=1))
    # the rounding errors can give small negative probabilities
    return torch.linalg.matrix_exp(generator * dt).clamp(min=0.0).float()


def _validate_weights(weights: Expr, shape: tuple[int, ...], name: str) -> None:
    r"""Check constant weights.

    Args:
        weights: The expression of the weights.
        shape: The expected shape.
        name: The name of the argument.

    Raises:
        ValueError: if the weights are constant and have another shape,
            or a row is not valid.
    """
    if not isinstance(weights, Constant):
        return
    value = weights.tensor
    if value.shape != shape:
        msg = f"`{name}` has to have the shape {shape} (received {tuple(value.shape)})"
        raise ValueError(msg)
    to_probabilities(value.to(torch.get_default_dtype()), name=name)


def _make_probabilities(weights: torch.Tensor, name: str) -> torch.Tensor:
    r"""Make the probabilities of each row of weights.

    Args:
        weights: The weights, along the last dimension.
        name: The name of the weights.

    Returns:
        The probabilities.

    Raises:
        ValueError: if a weight is negative or not finite, or a row has
            no positive weight.
    """
    return _make_cdf(weights, name).diff(dim=-1, prepend=weights.new_zeros(*weights.shape[:-1], 1))


def _make_cdf(weights: torch.Tensor, name: str) -> torch.Tensor:
    r"""Make the cumulative probabilities of each row of weights.

    Args:
        weights: The weights, along the last dimension.
        name: The name of the weights.

    Returns:
        The cumulative probabilities. The last one of a row is 1.

    Raises:
        ValueError: if a weight is negative or not finite, or a row has
            no positive weight.
    """
    weights = weights.to(torch.get_default_dtype())
    if not torch.all(torch.isfinite(weights) & (weights >= 0)):
        msg = f"All the values of `{name}` have to be finite and non-negative"
        raise ValueError(msg)
    if not torch.all(weights.amax(dim=-1) > 0):
        msg = f"Each row of `{name}` has to have a positive weight"
        raise ValueError(msg)
    cdf = rescale_weights(weights).cumsum(dim=-1)
    return cdf / cdf[..., -1:]

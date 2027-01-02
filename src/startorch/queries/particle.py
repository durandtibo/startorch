r"""Contain the particle filter of the recurrences whose states are
hidden."""

from __future__ import annotations

__all__ = ["particle_filter"]

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge, validate_int, validate_isinstance

from startorch.core.density import Estimate
from startorch.core.plan import compute_node
from startorch.core.stream import Stream
from startorch.queries.chain import find_descendants, find_known, step_densities
from startorch.queries.evaluate import compute_deterministic
from startorch.queries.values import join_tasks, read_values, split_tasks, split_values
from startorch.utils.mask import apply_masks

if TYPE_CHECKING:
    from collections.abc import Callable

    from startorch.core.expr import Context, Expr
    from startorch.core.model import Model, ModelGraph
    from startorch.core.var import Var


def particle_filter(
    model: Model,
    target: str,
    values: Mapping[str, torch.Tensor],
    *,
    num_particles: int = 1000,
    rng: torch.Generator | Stream | int | None = None,
) -> Estimate:
    r"""Estimate the state of each step of a recurrence given the values
    up to this step, with a bootstrap particle filter.

    At each step, the particles follow the recurrence, are weighted by
    the density of the observed values of the step, and are resampled.
    The observed values of a step can depend on its state and on the
    observed values of the other steps, not on the other states. This is
    checked on the estimated states.

    A step needs the densities of the whole sequence, so the time is
    quadratic in the number of steps.

    Args:
        model: The model.
        target: The name of the states, a ``Scan`` of floats that reads
            its previous value only.
        values: The values of the observed variables.
        num_particles: The number of particles of each example.
        rng: The source of randomness.

    Returns:
        The mean and the standard deviation of the states, of shape
            ``(num_examples, length, *event)``, and the effective sample
            size, of shape ``(num_examples, length)``. The padded steps
            are 0.

    Raises:
        TypeError: if ``values`` is not a mapping, a value has not the
            kind of its variable or ``num_particles`` is not an integer.
        ValueError: if the target is unknown, a value is missing,
            ``num_particles`` is lower than 1 or the values are
            impossible for all the particles.
        NotImplementedError: if the target is not such a recurrence, or
            an observed value depends on the states of other steps.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> from startorch.processes import Scan, prev
    >>> from startorch.queries import particle_filter
    >>> walk = Scan(init={"x": 0.0}, step={"x": prev("x") + Normal()}, output="x")
    >>> model = Model({"s": walk, "y": Normal(mean="s")})
    >>> estimate = particle_filter(model, "s", {"y": torch.zeros(2, 3)}, rng=1)
    >>> estimate.mean.shape, estimate.effective_sample_size.shape
    (torch.Size([2, 3]), torch.Size([2, 3]))

    ```
    """
    graph = model.graph
    graph.check_names([target])
    var = graph.schema[target]
    index = graph.current[target]
    node = graph.plan.nodes[index]
    if not graph.defined[target] or not node.expr.has_transition or var.kind != "float":
        msg = f"{target!r} is not a recurrence of floats that can be filtered"
        raise NotImplementedError(msg)
    validate_int(num_particles, name="num_particles")
    validate_ge(num_particles, 1, name="num_particles")
    validate_isinstance(values, Mapping, name="values")
    observed = {name: value for name, value in values.items() if name != target}
    observed, num_tasks = join_tasks(graph, observed)
    given, context = read_values(graph, observed)
    given = split_values(graph, given)
    num_examples, length = context.num_examples, context.sizes["time"]
    stream = Stream.from_rng(rng)
    total = num_examples * num_particles
    mask = context.masks.get(
        "time", torch.ones(num_examples, length, dtype=torch.bool, device=context.device)
    )
    # the observed values, once for each particle
    repeated = {
        name: value.repeat_interleave(num_particles, dim=0) for name, value in given.items()
    }
    particle_context = replace(
        context,
        num_examples=total,
        indices=torch.arange(total, device=context.device),
        masks={"time": mask.repeat_interleave(num_particles, dim=0)} if context.masks else {},
    )
    known = find_known(graph, repeated, particle_context)
    inputs = {
        key: compute_deterministic(graph, target, i, known, particle_context)
        if not graph.plan.nodes[i].expr.draws
        else _draw_node(graph, i, known, particle_context, stream=stream.child(key))
        for key, i in node.inputs.items()
    }
    variables = {key: graph.plan.nodes[i].var for key, i in node.inputs.items()}
    after = find_descendants(graph, index)

    def densities(states: torch.Tensor) -> torch.Tensor:
        return step_densities(
            graph,
            target,
            states,
            given=repeated,
            known=known,
            context=particle_context,
            after=after,
        )

    mean, std, size = _filter_steps(
        node.expr,
        inputs,
        variables,
        densities,
        context=particle_context,
        mask=mask,
        num_particles=num_particles,
        stream=stream,
        target=target,
    )
    known = find_known(graph, given, context)
    _check_local(
        lambda states: step_densities(
            graph, target, states, given=given, known=known, context=context, after=after
        ),
        # reversed, so the states differ from the ones of the filter steps
        mean.flip(1),
        target,
    )
    return Estimate(
        split_tasks(apply_masks(mean, ("time",), context.masks), num_tasks),
        split_tasks(apply_masks(std, ("time",), context.masks), num_tasks),
        split_tasks(apply_masks(size, ("time",), context.masks), num_tasks),
    )


def _filter_steps(
    expr: Expr,
    inputs: Mapping[str, torch.Tensor],
    variables: Mapping[str, Var],
    densities: Callable[[torch.Tensor], torch.Tensor],
    *,
    context: Context,
    mask: torch.Tensor,
    num_particles: int,
    stream: Stream,
    target: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Run the particles over the steps.

    Args:
        expr: The expression of the states.
        inputs: The value of each input of the expression, once for each
            particle.
        variables: The description of each input.
        densities: The function that computes the density of the
            observed values of each step from the states of the
            particles.
        context: The context of the particles.
        mask: The padding mask, of shape ``(num_examples, length)``.
        num_particles: The number of particles of each example.
        stream: The random stream of the filter.
        target: The name of the states.

    Returns:
        The mean and the standard deviation of the states of each step,
            and the effective sample size.

    Raises:
        ValueError: if the values are impossible for all the particles.
    """
    num_examples, length = mask.shape
    total = context.num_examples
    state = expr.initial_state(inputs, variables, total)
    event = state.shape[1:]
    means = state.new_zeros(num_examples, length, *event)
    stds = means.clone()
    sizes = torch.zeros(num_examples, length, device=context.device)
    for t in range(length):
        state = expr.next_state(
            state, inputs, variables, context=context, stream=stream.child("step").child(str(t))
        )
        # the density of a step only reads its state
        states = state.unsqueeze(1).expand(total, length, *event)
        weights = densities(states)[:, t].reshape(num_examples, num_particles)
        weights = weights.masked_fill(~mask[:, t : t + 1], 0.0)
        if (weights == -torch.inf).all(dim=1).any():
            msg = f"The values of step {t} are impossible for all the particles of {target!r}"
            raise ValueError(msg)
        weights = torch.softmax(weights, dim=1)
        particles = state.reshape(num_examples, num_particles, *event)
        scaled = weights.reshape(num_examples, num_particles, *[1] * len(event))
        mean = (scaled * particles).sum(dim=1)
        means[:, t] = mean
        stds[:, t] = (scaled * (particles - mean.unsqueeze(1)) ** 2).sum(dim=1).sqrt()
        sizes[:, t] = 1.0 / weights.square().sum(dim=1)
        uniform = context.keys(stream.child("resample").child(str(t))).uniform((total,))
        state = state[_resample(weights, uniform[::num_particles])]
    return means, stds, sizes


def _draw_node(
    graph: ModelGraph,
    index: int,
    known: dict[int, torch.Tensor],
    context: Context,
    *,
    stream: Stream,
) -> torch.Tensor:
    r"""Draw the value of a node that reads only known values, such as
    the state before the first step.

    Args:
        graph: The graph of the model.
        index: The index of the node.
        known: The values of nodes, by index.
        context: The context of the call.
        stream: The random stream of the node.

    Returns:
        The value.

    Raises:
        NotImplementedError: if a node that it reads is random and
            unknown.
    """
    node = graph.plan.nodes[index]
    inputs = {
        key: compute_deterministic(graph, key, i, known, context) for key, i in node.inputs.items()
    }
    variables = {key: graph.plan.nodes[i].var for key, i in node.inputs.items()}
    return compute_node(node, inputs, variables, context=context, stream=stream)


def _resample(weights: torch.Tensor, uniform: torch.Tensor) -> torch.Tensor:
    r"""Draw the particles of each example with systematic resampling.

    Args:
        weights: The weights, of shape
            ``(num_examples, num_particles)``, that sum to 1.
        uniform: A uniform value in ``[0, 1)`` for each example.

    Returns:
        The index of each new particle among all the particles, of shape
            ``(num_examples * num_particles,)``.
    """
    num_examples, num_particles = weights.shape
    steps = torch.arange(num_particles, device=weights.device)
    points = (uniform.unsqueeze(1) + steps) / num_particles
    indices = torch.searchsorted(weights.cumsum(dim=1), points.to(weights.dtype), right=True)
    # the last cumulative weight can be lower than 1 because of the rounding
    indices = indices.clamp(max=num_particles - 1)
    offsets = torch.arange(num_examples, device=weights.device) * num_particles
    return (indices + offsets.unsqueeze(1)).flatten()


def _check_local(
    densities: Callable[[torch.Tensor], torch.Tensor], states: torch.Tensor, target: str
) -> None:
    r"""Check that the density of each step only reads the state of this
    step.

    Args:
        densities: The function that computes the density of each step
            from the states.
        states: A sequence of states, of shape
            ``(num_examples, length, *event)``.
        target: The name of the states.

    Raises:
        NotImplementedError: if a density depends on the states of other
            steps.
    """
    together = densities(states)
    for t in range(states.shape[1]):
        alone = densities(states[:, t : t + 1].expand_as(states))
        if not torch.allclose(alone[:, t], together[:, t], rtol=1e-4, atol=1e-4):
            msg = (
                f"{target!r} cannot be filtered: an observed value does not only depend on "
                "the state of its step"
            )
            raise NotImplementedError(msg)

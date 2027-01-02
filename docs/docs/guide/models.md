# Expressions and models

## Expressions

An expression is a value for each example: a law, a time series, an operation applied to other
expressions, or a constant. Every expression has a `sample` method.

Wherever an expression is expected you can give a number, a tensor, another expression or, in a
model, the name of a variable.

```pycon
>>> from startorch import Model, ref, shared
>>> from startorch.laws import Bernoulli, Normal
>>> from startorch.ops import Exp, Sigmoid
>>> model = Model(
...     {
...         "x": Normal(shape=(8,)),
...         "w": shared(Normal(shape=(8, 1))),
...         "h": ref("x") @ ref("w"),
...         "scale": Exp()("h"),
...         "y": Normal(mean="h", std="scale"),
...         "label": Bernoulli(prob=Sigmoid()("y")),
...     },
...     outputs=["x", "label"],
... )
>>> batch = model.sample(128, rng=0)
>>> {name: tuple(value.shape) for name, value in batch.items()}
{'x': (128, 8), 'label': (128, 1)}

```

## Shapes

A value has the shape `(num_examples, *axes, *event)`: the named axes, such as `time`, then the
event shape of one step. Values align by axis name, and a value without an axis is repeated along
it. A law declares its axes with `axes`, and an expression also has the axes of its inputs.

A model is checked when it is built: an unknown name, a cycle or a shape that does not fit raises
before any sampling. `schema` describes the outputs.

```pycon
>>> model.schema["label"]
Var(kind='int', shape=(1,), axes=(), categories=2, random=True, shared=False, role=None)

```

## Shared expressions and nested models

An expression object that is used twice is one value, and two objects are two independent values.

```pycon
>>> from startorch.laws import Uniform
>>> u = Uniform()
>>> Model({"difference": u - u}).sample(3, rng=1)["difference"]
tensor([0., 0., 0.])

```

A random expression object cannot be used in two models, such as a model and its nested model or
the same nested model twice, or both inside and outside the step of a `Scan`: it would give two
values, so building the model raises. To use one value, make it a variable and read it by its name.
For independent values, create one object for each use.

A variable can be a model. Its variables are named `name/variable`: its own expressions read them
by their short name, and the other expressions by their full name.

```pycon
>>> from startorch.core import Ref
>>> user = Model({"age": Uniform(18.0, 80.0)})
>>> model = Model({"user": user, "adult": Ref("user/age") > 30})
>>> list(model.sample(3, rng=1))
['user/age', 'adult']

```

## Axes and variable sizes

`sample` needs the size of each axis of the model, which `Model.axes` gives. With a pair
`(min, max)`, each example has its own size: the batch has an `<axis>_mask` that is `True` on the
real steps, and the padded steps are 0.

```pycon
>>> series = Model({"x": Normal(axes="time")})
>>> series.axes
('time',)
>>> batch = series.sample(4, sizes={"time": (2, 6)}, rng=1)
>>> sorted(batch), tuple(batch["time_mask"].shape)
(['time_mask', 'x'], (4, 6))

```

## Randomness

`rng` is an integer seed, a `torch.Generator`, a `Stream` or `None` for the global generator.
Each variable has its own random stream, named by its name, so adding, removing or reordering
variables does not change the values of the others.

```pycon
>>> import torch
>>> first = Model({"x": Normal()}).sample(3, rng=1)["x"]
>>> second = Model({"w": Normal(), "x": Normal()}).sample(3, rng=1)["x"]
>>> torch.equal(first, second)
True

```

The values are only stable for a given release of `startorch`, version of `torch` and device.

Each example has an address, so any range of examples can be computed alone:

```pycon
>>> from startorch.laws import Normal
>>> expr = Normal(shape=(3,))
>>> torch.equal(expr.sample(index=range(4, 8), rng=1), expr.sample(8, rng=1)[4:])
True

```


## Truncation and mixtures

```pycon
>>> from startorch.laws import Mixture, Truncated
>>> values = Truncated(Normal(), low=0.0, high=1.0).sample(100, rng=1)
>>> bool(((values >= 0) & (values <= 1)).all())
True
>>> Mixture([Normal(-5.0), Normal(5.0)], weights=[1.0, 3.0]).sample(4, rng=1).shape
torch.Size([4])

```

## Shared values

`shared` makes a value that is drawn once per task and shared by its examples, such as the weights of
a regression:

```pycon
>>> import startorch as st
>>> from startorch.laws import Normal
>>> model = st.Model(
...     {
...         "w": st.shared(Normal(shape=(8, 1))),
...         "x": Normal(shape=(8,)),
...         "y": Normal(mean=st.ref("x") @ st.ref("w"), std=0.1),
...     }
... )
>>> one = model.sample(128, rng=0)  # the task 0
>>> one["x"].shape, one["w"].shape
(torch.Size([128, 8]), torch.Size([8, 1]))
>>> many = model.sample(128, tasks=256, rng=0)
>>> many["x"].shape, many["w"].shape
(torch.Size([256, 128, 8]), torch.Size([256, 8, 1]))

```

`tasks` is a number of tasks or their indices: the values of a task only depend on its index, so
`tasks=range(100, 101)` gives `many[100:101]`. `split` gives other examples of the same tasks:

```pycon
>>> test = model.sample(128, rng=0, split="test")
>>> bool((test["w"] == one["w"]).all()), bool((test["x"] == one["x"]).all())
(True, False)

```

Everything that a shared value draws is drawn once per task. It can read constants and other shared
values, but not a random value of each example, and a step of a `Scan` cannot have one: make it a
variable and read it by its name. A shared value over an axis of variable size has the largest size:
only the values of the examples are masked.

The queries take the shared values of a batch as they are: `log_prob` gives the log densities of the
examples given them, of shape `(num_tasks, num_examples)` with tasks. In a model whose variables are
all shared, there is one example per task, whose density is the one of the shared values. `condition`
draws the shared values of each particle.

## Recipes and functions as operations

A function decorated with `recipe` returns a model whose configuration is its call, also after `do`
and `update`:

```pycon
>>> from startorch.core import recipe
>>> @recipe
... def noisy(*, std: float = 1.0) -> Model:
...     return Model({"value": Normal(std=std)})
...
>>> noisy(std=2.0)
noisy(std=2.0)

```

A function on tensors becomes an operation with `op`, given the function that describes its output.
Both have to be importable to write the configuration:

```pycon
>>> import torch
>>> from startorch.core import Var, op
>>> def describe(x: Var) -> Var:
...     return Var("int", categories=2)
...
>>> @op(infer=describe)
... def parity(x: torch.Tensor) -> torch.Tensor:
...     return x.sum(dim=-1).long() % 2
...
>>> parity.apply(torch.tensor([[1, 1, 1]]))
tensor([1])

```

## Roles

`roles` says which variables are the inputs, the targets and the latent variables of the task of a
model. A variable that is not an output is latent. The [scores of an oracle](queries.md) read them:

```pycon
>>> model = Model({"x": Normal(), "y": Normal(mean="x")}, roles={"x": "input", "y": "target"})
>>> model.schema["y"].role
'target'

```

## Describing a model

`describe` gives the variables of a model, their description and what each one reads:

```pycon
>>> from startorch import Model
>>> from startorch.laws import Normal
>>> model = Model(
...     {"x": Normal(shape=(3,)), "y": Normal(mean="x")}, roles={"x": "input", "y": "target"}
... )
>>> print(model.describe())
name  kind   shape  axes  categories  random  shared  role    output  reads
x     float  (3,)   -     -           yes     no      input   yes     -
y     float  (3,)   -     -           yes     no      target  yes     x

```

# `startorch`: target state and the changes to reach it

`startorch` generates synthetic data (tensors, sequences, time series, small datasets) with
PyTorch, from recipes that the user composes. This document gives the **properties** the package
must have, what differs today, the target design, and the changes to make to `main` (`ea7016e4`).

It replaces the previous version, whose nine steps are merged (pull requests 1147 to 1156). That
redesign gave one `Generator`, one `Op`, named random streams and the `compose` package. What
limits the package next:

- the data that flows through a composition is only described by its **key names**, so most
  mistakes show at the first batch, or not at all;
- there are **two ways to derive a key** (`Graph` nodes and transformers of batches), with
  different rules;
- named streams are built by **drawing from a `torch.Generator`** at every composite, which costs
  a device synchronisation each time.

The design below is: **one graph, one path-based random stream, one description of the data**.

Items marked **[verified]** were reproduced with throw-away scripts (Python 3.14.11, torch 2.16.0,
coola 2.0.1, Apple M1, CPU and MPS); **[reading]** comes from the code. Nothing in `src`, `tests` or
`docs` is changed by this document.

## Constraints

1. **Simple and easy to maintain.** A rule is enforced in one place. The redesign has to remove
   more public concepts than it adds.
2. **Breaking changes are accepted.** `0.3.0` is not released and the API is not stable. No alias
   and no deprecation period. The future state matters more than the past one.
3. **No new dependency**: `torch`, `coola`, `batchtensor` and `typing-extensions`, with
   `matplotlib` and `numpy` optional.
4. **No slowdown** of the generation of a batch on any device.

## 1. Properties of the package

_(new)_ is not in [the user guide](../docs/docs/guide/properties.md) today, _(changed)_ replaces or
extends a statement of the guide. The others are kept.

| Property                               | Statement                                                                                                                                                                                                                                    | Enforced by                        |
| -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| Caller-owned shape                     | A generator fills the `size` it is given: a tensor of shape `size`, or a batch whose values start with `size`. A dimension of length 0 is valid. A negative, non-integer or unsupported number of dimensions raises.                          | `Generator.generate`               |
| Batch-independent                      | No object fixes a batch size or a sequence length, except stored data (`Vanilla`), which bounds them.                                                                                                                                        | contract tests                     |
| Described data _(new)_                 | A generator describes what it makes: for each key its kind (`float`, `int`, `bool`), its feature shape and whether it has a time axis. A part that is not known is declared unknown, never guessed. The output matches the description.       | `Field`, `Generator.generate`      |
| Checked composition _(changed)_        | What the descriptions can tell (a missing key, a wrong kind, a wrong feature size, a time operation on data without time) raises **at construction**.                                                                                        | `Op.infer`, `Graph`, combinators   |
| Composable _(changed)_                 | Any combinator accepts any generator, of tensors or of batches, when it makes sense. **Any generator can be the start of a graph.** A child is an object, a configuration or a number.                                                       | `compose`                          |
| Stable under composition               | The values of a child depend only on the seed and on its **path** of names from the root. Adding, removing or reordering other children does not change them.                                                                                | `Stream`                           |
| Reproducible _(changed)_               | Randomness comes only from `rng`: `None`, a seed, a `torch.Generator` or a `Stream`. The same seed, size, release, `torch` version and device give the same values. A saved dataset records these versions.                                  | `Stream`, golden tests             |
| Independent weights _(new)_            | Two objects with random weights are independent unless the user gives them the same seed. No seed is shared by default.                                                                                                                      | `seed` is required                 |
| Pure                                   | No call changes the object, its arguments or its input. No object is stateful (the block cache of a dataset excepted), and there is no mutable global registry. A generated tensor belongs to the caller.                                     | contract tests                     |
| One device rule _(changed)_            | A generator returns values on `device`, else on the device of a `torch.Generator`, else on the default device. An op keeps the device of its inputs. Building works under any default device.                                                | `Generator.generate`               |
| Predictable dtype                      | Sampled floating values have `torch.get_default_dtype()`; indices, states and tokens are `int64`; the dtype never depends on the draws.                                                                                                      | `Field`, contract tests            |
| Correct                                | A law returns samples of the documented law within its bounds. A dataset matches its definition. A process that diverges raises.                                                                                                             | law and dataset tests              |
| Padding-safe _(changed)_               | If a batch has a `mask`, it has the shape `(batch, seq)` and is `True` on the real steps, which come first. Every combinator keeps this true or raises; a mask of the wrong shape raises.                                                    | `Graph`, mask contract test        |
| Strict                                 | A wrong argument raises at construction with its name. Nothing is silently truncated, wrapped, broadcast, ignored or skipped.                                                                                                                | `Domain`, `coola.validation`       |
| Configurable                           | Every object is built from `{"_target_": ...}` with plain data, and `to_config` gives it back as standard JSON. The wrong kind of object raises `TypeError`.                                                                                 | `Component`                        |
| Scalable _(new)_                       | Reading examples by index, shuffled or not, generates each block of a batch of indices once. A constant parameter costs no device synchronisation, and neither does splitting a stream.                                                      | `data`, benchmarks                 |
| Few concepts _(changed)_               | **Two** things to implement: a `Generator` (makes data from a size) and an `Op` (tensors to tensors). One graph composes them. One class per behaviour, one way to get an output.                                                            | review rule, layering contracts    |
| Extensible with one method             | A custom generator or op implements one method. Describing its data is optional and only adds checks. Size checks, `repr`, configuration and every combinator come for free.                                                                  | the two base classes               |
| Lazy optional libraries, PyTorch first | Only `plot` uses `matplotlib` and `numpy`. Data is a `torch.Tensor`, a number or a nested list. A helper of `coola` is used, not rewritten.                                                                                                  | integration test, review rule      |

Not guaranteed, and documented as such: identical values across releases, `torch` versions or
devices; full MPS support; the exclusive upper bound to the last bit; the domain of an elementwise
`torch` operation; and safety of a configuration from an untrusted source.

## 2. What differs today

`main` is healthy: 3,414 unit tests pass, the whole suite gives 5,646 passed and 556 skipped,
`ruff`, `ty` and the 3 `import-linter` contracts are clean, `src` has no `noqa`, `type: ignore` or
`pragma`, and the unit tests miss no line (one partial branch, `plot/sequence.py:16`)
**[verified]**. The gaps below are not visible in coverage.

### 2.1 Wrong or surprising results

| #   | Property            | Today                                                                                                                                                                                        | Evidence       |
| --- | ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F1  | Independent weights | `Affine`, `MLP`, `Classification` and others default to the same `seed`. Two nodes `Node(["z"], Affine(3, 2))` of a graph give **identical** keys.                                           | **[verified]** |
| F2  | Strict, padding     | A corruption ignores a `mask` whose shape does not match the value: with a mask `(2, 3)` and a value `(2, 4)`, every step is corrupted, padded ones included, without an error.              | **[verified]** |
| F3  | Described data      | `Periodic(Friedman1Regression(), 2)` repeats **examples** as if the second batch dimension were time.                                                                                        | **[verified]** |
| F4  | Reproducible        | `dataset.json` of `write_shards` has neither the `startorch` nor the `torch` version, although values are only stable for a given pair.                                                      | **[verified]** |

### 2.2 Design

| #   | Property            | Today                                                                                                                                                                                                                                                             | Evidence       |
| --- | ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| F5  | Checked composition | `Affine(4, 1)` on a parent of 3 features, `LabelNoise` on a `float` key and `Lut` on a `float` key are all built. The mistake can only show at the first batch.                                                                                    | **[verified]** |
| F6  | One way             | A key is derived by a `Node` (in `Graph`) or by `Apply` (a transformer); noise by `Node(noise=...)` or `AdditiveNoise`; an op is applied by `Map`, `Transform` or both. `sequence.Cumsum` and `sequence.Sort` are generators that wrap an operation.              | **[reading]**  |
| F7  | Composable          | A dataset cannot be the start of a `Graph` (`TypeError`), so a causal child of a dataset needs the other system (`Transform` and `Apply`), which has no noise and no named order.                                                                                 | **[verified]** |
| F8  | Few concepts        | `Transformer` is a third concept with its own `Sequential`, key declarations (`out_keys`) and base classes, used only for what a graph of ops can express.                                                                                                        | **[reading]**  |

### 2.3 Performance and scale

| #   | Property | Today                                                                                                                                                                                                                                                                                                                                | Evidence       |
| --- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------- |
| F9  | Scalable | On MPS, `Normal().generate((64, 128))` takes 1.5 to 2.2 ms against 21 µs for `torch.randn`, and a `Map` of four `Normal` takes 10 to 16 ms. Constant parameters are turned into tensors and checked with `.all()` at **every call** (most of the time of a profile), and `split` calls `.item()` (about 0.2 ms) at every composite. | **[verified]** |
| F10 | Scalable | Shuffled reading of a `BlockDataset` of 100,000 examples in blocks of 1,024 generated 992 blocks for 1,000 examples (54 µs per example against 2 µs in order, with the cheap `SwissRoll`; the cost grows with the block and the generator).                                                                                         | **[verified]** |

## 3. Target architecture

```text
   Generator                          Op
   size, stream -> Tensor | Batch     *tensors, stream -> tensor(s)
   spec -> Field | {key: Field}       infer(*fields) -> field(s)
          \                          /
           \______ compose.Graph ___/          Component (repr, config, resolve)
```

### 3.1 `Stream`: randomness by path

```python
@dataclass(frozen=True)
class Stream:
    seed: int
    path: tuple[str, ...] = ()

    def child(self, name: str) -> Stream: ...  # pure: no draw, no device
    def torch(self, device: torch.device) -> torch.Generator: ...  # seeded by sha256(seed, path)
```

- `generate(size, *, rng=None, device=None)` converts `rng` once. A `torch.Generator` or `None`
  gives one draw, which becomes the seed; an `int` is the seed itself, with no draw at all.
- A composite calls `stream.child(name)`; only a leaf makes a `torch.Generator`. `split` and
  `derive_seed` are replaced.
- A custom `_generate` receives `stream` and `device` instead of `rng`. A leaf writes
  `torch.randn(size, generator=stream.torch(device), device=device)`.
- The path is hashed as a tuple, so `("a", "b")` and `("a/b",)` differ.

### 3.2 `Field`: what the data is

```python
@dataclass(frozen=True)
class Field:
    kind: Literal["float", "int", "bool"] | None = None
    shape: tuple[int | None, ...] | None = None  # feature dimensions, after batch and time
    time: bool | None = None
```

- `Generator.spec` is a `Field` or a `dict` of `Field`. It replaces `keys`, which becomes
  `tuple(spec)`. `Op.infer(*fields)` gives the description of its outputs.
- The defaults are "unknown". A custom class that implements one method behaves as today; a
  built-in class declares its fields.
- A check runs only when both sides are known. `generate` compares the output with the known parts:
  data types and shapes only, so no device synchronisation.
- Time is what `Periodic`, `Merge`, `VariableLength` and the mask need. A tabular dataset declares
  `time=False`, so `Periodic` on it raises (F3). A tensor law declares `time=None`, so that it can
  still be used in a time series.
- Not described: value ranges, batch dimensions, relations between keys. This is not a type system.

### 3.3 One `Graph` for every batch

`compose.Graph` replaces `example.Graph`, `compose.Union`, `compose.Transform` and the
`transformer` package.

```python
Graph(
    sources=[Friedman1Regression(seed=1)],  # generators of batches that start the batch
    nodes={
        # a new key, computed from others
        "cost": Node(["target"], ops.Affine(1, 1, seed=2), noise=Normal(std=0.1)),
        # a node with its own name as parent overwrites the key of a source
        "feature": Node(["feature"], ops.MissingValues(rate=0.1), extra=["feature_missing"]),
    },
    outputs=["feature", "feature_missing", "cost"],  # None keeps every key
)
```

| Today                                                       | In a graph                                        |
| ----------------------------------------------------------- | ------------------------------------------------- |
| `Union([a, b])`                                             | `sources=[a, b]`                                  |
| `Apply(op, ["a"], "b")`                                     | `"b": Node(["a"], op)`                            |
| `Transform(batch, Sequential([...]))`                       | one node per key; `op.Sequential` for one key     |
| `Select`, `Remove`                                          | `outputs`                                         |
| `MissingValues`, `Outliers`, `LabelNoise`, `BlockMissing`   | ops with two outputs (`Node.extra`)               |
| `Quantize`                                                  | an op                                             |
| `AdditiveNoise(key, g)`                                     | `Node([key], ops.Add(), noise=g)`                 |
| `Drift(key, g)`                                             | `Node([key], ops.Add(), noise=Cumsum of g)`       |

- A node that **overwrites** a key with a time axis changes the real steps only. This one rule
  replaces the mask logic of the corruptions, and it raises on a mask of the wrong shape (F2).
- A node name is the name of its stream, so adding a corruption does not change the values of the
  data it corrupts.
- A parent defined by a node is read after that node. A node that lists itself reads the value of
  the source; without a source it is a cycle and raises.
- `Op.num_outputs` is 1 by default; an op with more returns a tuple.

The cost: corrupting one key of a dataset is one line longer than
`Transform(x, MissingValues("feature", rate=0.1))` (decision D2).

### 3.4 Operations over time

`Cumsum` and `Sort` become ops along the time axis (`Map(ops.Cumsum(), [x])`), and the generators
that only wrap them are removed. `sequence` keeps what **makes** a series: processes, chains and
`Constant`. `sequence.Cat` moves to `compose`, and accepts batches.

### 3.5 Cheap constant parameters

A constant parameter is checked once, at construction, and passed to the law as a number. Only a
parameter made by a generator is checked at each call, with one combined reduction. `random` keeps
checking its arguments, as a public function must; the generators call the unchecked kernels.

### 3.6 Datasets by index

- `BlockDataset.__getitems__` groups a batch of indices by block, and a `BlockSampler` shuffles
  the blocks then the examples of a block, so a shuffled epoch generates each block once (F10).
  This changes the order of the shuffle, not the values.
- `dataset.json` records a format number and the `startorch` and `torch` versions (F4).

### 3.7 Layout and layering

```text
startorch/
  core/       Component, Generator, Op, Field, Stream, Full, resolve, recipe
  random/     one function per law, the truncated sampler
  op/         arithmetic, elementwise, time, matrix, models, corruptions
  tensor/     laws and tensor generators without a time axis
  sequence/   processes that need a time axis
  compose/    Graph, Node, Map, Choice, Periodic, Merge, VariableLength, Vanilla, Cat
  example/    tabular/, task/, timeseries/
  data/       BlockDataset, BlockSampler, write_shards
  plot/       matplotlib
  utils/      device, domain, mask, tensor, validation
```

Layers, from the top: `data`, `example | plot`, `compose`, `sequence`, `tensor | op`, `core`,
`random`, `utils`.

## 4. Public API after the change

| Today                                            | After                                                |
| ------------------------------------------------ | ---------------------------------------------------- |
| `generate(size, *, rng=None)`                    | `generate(size, *, rng=None, device=None)`           |
| `split`, `derive_seed`                           | `Stream`                                             |
| `keys`, `Transformer.out_keys`                   | `spec`, `Op.infer` (`keys` is read-only)             |
| `Transformer`, `startorch.transformer`           | removed: `compose.Graph` and `op`                    |
| `example.Graph`, `example.Node`                  | `compose.Graph`, `compose.Node`                      |
| `compose.Union`, `compose.Transform`             | `Graph(sources=...)`, `Map`                          |
| `sequence.Cumsum`, `sequence.Sort`               | `op.Cumsum`, `op.Sort`                               |
| `sequence.Cat`                                   | `compose.Cat`                                        |
| `seed=DEFAULT_SEED`                              | `seed` is a required keyword argument                |
| the values of a seed                             | all generators change once                           |
| saved configurations                             | some `_target_` paths change, no converter           |

The dictionary batch, the `mask` key, the configuration format, the tensor laws, `Map`, `Choice`,
`Periodic`, `Merge`, `VariableLength`, `Vanilla` and the dataset names stay.

## 5. Dependents

- **Docs.** `properties.md`, `composing.md`, `operations.md`, `reproducibility.md`,
  `writing_generator.md`, `examples.md`, `recipes.md`, `refs/`, the generator list and the README.
- **Tests.** The golden values change in step 4 only. Tests move with their classes.
- **Benchmarks and notebooks.** Add the MPS and CUDA cases to the benchmarks; run the notebooks in
  the pull requests that change their calls, because they do not run on pull requests.
- **Tracking.** The pull request numbers in section 7, `roadmap.md` and issue #232.

## 6. Evidence: a prototype of `Stream`

A 10-line `Stream` with `child` and `generator` methods **[verified]**:

| Check                                          | Result |
| ---------------------------------------------- | ------ |
| a child does not depend on its siblings        | yes    |
| two names give different values                | yes    |
| `("a", "b")` and `("a/b",)` give other streams | yes    |

Time for `(64, 128)` values, two runs, Apple M1:

| Case                             | CPU      | MPS           |
| -------------------------------- | -------- | ------------- |
| today, one `Normal`              | 169 µs   | 1.9 to 2.2 ms |
| today, `Map` of four `Normal`    | 580 µs   | 13 to 16 ms   |
| prototype, four named streams    | 350 µs   | 110 to 200 µs |
| raw `torch.randn`, four times    | 335 µs   | 42 to 44 µs   |

The prototype draws and scales the values and has **no value check**, so it combines sections 3.1
and 3.5 and is a lower bound, not the expected time of the package. `Field`, the graph and CUDA
were **not** prototyped.

## 7. Changes to reach the target state

One branch and one pull request per step, stacked. Each step updates its tests and docs and leaves
`main` working. Steps 1 to 3 stand alone and are worth doing even if the redesign is rejected.

| Step | Branch                                | Change                                                         | Fixes      | PR  |
| ---- | ------------------------------------- | -------------------------------------------------------------- | ---------- | --- |
| 1    | `bugfix/fix-seeds-and-mask-shape`     | Required weight seeds; a mask of the wrong shape raises.       | F1, F2     | #1160 |
| 2    | `feat/add-block-batching`             | `__getitems__`, `BlockSampler`, versions in `dataset.json`.    | F4, F10    | #1161 |
| 3    | `perf/skip-constant-checks`           | Section 3.5.                                                   | F9         | #1163 |
| 4    | `feat/add-path-streams`               | `Stream` and `device`. New golden values.                      | F9         | #1164 |
| 5    | `feat/add-field-specs`                | `Field`, `spec`, `Op.infer`, checks at construction.           | F3, F5     | #1165 |
| 6    | `feat/extend-graph`                   | `sources`, `outputs`, `extra`, overwrite rule, move to compose. | F7        | #1166 |
| 7    | `refactor/remove-transformers`        | Corruptions as ops; remove `transformer`, `Union`, `Transform`. | F6, F8    | #1167 |
| 8    | `refactor/move-time-ops`              | Section 3.4.                                                   | F6         | #1168 |
| 9    | `docs/update-properties`              | Section 1 in the user guide, guides, notebooks.                |            | #1169 |

## 8. Tests and gates

The rules of `CLAUDE.md` apply. Each property gets a **contract test over every public class**,
found by walking the packages, so a new class cannot miss it:

- **Description**: the generated data matches `spec`, also for a size of 0; every built-in class
  declares its kinds.
- **Streams**: adding a sibling leaves the values of the others equal; an `int` seed draws nothing
  from the global generator.
- **Weights**: every class with random weights needs `seed`.
- **Mask**: each combinator, given a padded batch, keeps the mask a prefix or raises.
- **Device and dtype**: each class is built under the `meta` default device.
- **Configuration**: the JSON round trip gives the same `repr` and values.
- **Gates**: `ruff`, `ty`, `import-linter`, doctests, coverage, and the benchmarks compared with
  `main` on CPU, plus MPS or CUDA by hand.

## 9. Decisions for the maintainers

The design assumes each recommendation.

| #   | Decision                                  | Recommendation                                                                      | Alternative and its cost                                                                    |
| --- | ----------------------------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| D1  | `Field` (the previous plan: keys only)    | **Add it**, optional. Keys alone miss F3 and F5.                                    | Keys and a time flag only: smaller, fixes F3, leaves shape and kind errors to the first batch. |
| D2  | Remove `Transformer`                      | **Yes.** One way to derive a key.                                                   | Keep it as sugar over `Graph`: shorter corruptions, two ways again.                         |
| D3  | Path-based `Stream`                       | **Yes.** No draw and no synchronisation per composite.                              | Keep `split`: values unchanged, F9 only partly fixed by step 3.                             |
| D4  | Weight seeds                              | **Required.** Explicit and simple.                                                  | Derive from the graph path: no argument, but weights change when a node is renamed.         |
| D5  | Batch type                                | **Keep `dict`.**                                                                    | `TensorDict`: a new dependency for little gain.                                             |
| D6  | `sequence.Cache` (pull request 1043)      | **Decline.** It is stateful and ignores `rng`.                                      | Exceptions to "Pure" and "Reproducible".                                                    |

## 10. Not covered

- Vectorising the loops over time: on CPU `(64, 1000)` takes 7 ms (`Markov`) to 25 ms
  (`HawkesProcess`) against 0.8 ms for `Wiener` **[verified]**.
- Identical values across devices (sampling on the CPU then moving).
- A streaming `IterableDataset`, `torch.compile` and `vmap`.
- New laws or datasets.
- Removing `typing-extensions` (issue #1146).
- CUDA, Windows and thread safety were not checked. CI and the release process were not reviewed.

# Dataset catalogue

Every dataset below is a model: `sample(num_examples, sizes=..., rng=...)` gives a dictionary of
tensors. The pages [Datasets](datasets.md) and [Querying a model](queries.md) show what you can do
with it. The [reference](../refs/datasets.md) documents every argument.

## Tabular data

The module is `startorch.datasets.tabular`.

### Classification

```pycon
>>> from startorch.datasets.tabular import (
...     BlobsClassification,
...     CheckerboardClassification,
...     CirclesClassification,
...     Classification,
...     HypercubeClassification,
...     MixedTable,
...     MoonsClassification,
...     MultiLabel,
...     SparseParity,
...     SpiralsClassification,
...     make_uniform_blobs,
... )
>>> datasets = [
...     BlobsClassification([[0.0, 0.0], [5.0, 5.0]]),
...     CheckerboardClassification(),
...     CirclesClassification(noise_std=0.1),
...     Classification(seed=1),
...     HypercubeClassification(num_classes=3, feature_size=4),
...     MoonsClassification(noise_std=0.1),
...     MultiLabel(seed=1),
...     SparseParity(seed=1),
...     SpiralsClassification(),
...     make_uniform_blobs(random_seed=1),
... ]
>>> all("target" in dataset.sample(4, rng=1) for dataset in datasets)
True
>>> sorted(MixedTable(seed=1).sample(4, rng=1))
['categorical', 'numerical', 'target']

```

### Regression

```pycon
>>> from startorch.datasets.tabular import (
...     Friedman1Regression,
...     Friedman2Regression,
...     Friedman3Regression,
...     Hierarchical,
...     LinearRegression,
...     SparseUncorrelated,
...     make_uniform_linear_regression,
... )
>>> datasets = [
...     Friedman1Regression(),
...     Friedman2Regression(),
...     Friedman3Regression(),
...     LinearRegression(weights=[1.0, 2.0]),
...     SparseUncorrelated(),
...     make_uniform_linear_regression(feature_size=20, random_seed=1),
... ]
>>> all(sorted(dataset.sample(4, rng=1)) == ["feature", "target"] for dataset in datasets)
True
>>> sorted(Hierarchical(seed=1).sample(4, rng=1))
['feature', 'group', 'target']

```

### Geometry, anomalies, recommendation and survival

```pycon
>>> from startorch.datasets.tabular import (
...     Anomaly,
...     Interactions,
...     Ranking,
...     RecommenderLogs,
...     SCurve,
...     Survival,
...     SwissRoll,
... )
>>> SwissRoll().sample(4, rng=1)["feature"].shape
torch.Size([4, 3])
>>> SCurve().sample(4, rng=1)["feature"].shape
torch.Size([4, 3])
>>> sorted(Anomaly(seed=1).sample(4, rng=1))
['feature', 'target']
>>> sorted(Interactions(seed=1).sample(4, rng=1))
['item', 'target', 'user']
>>> Ranking(seed=1).sample(4, rng=1)["feature"].shape
torch.Size([4, 10, 5])
>>> sorted(RecommenderLogs(seed=1).sample(4, rng=1))
['item', 'propensity', 'relevance', 'target', 'user']
>>> sorted(Survival(seed=1).sample(4, rng=1))
['event', 'feature', 'time']

```

## Sequence tasks

The module is `startorch.datasets.sequence`. The length of the sequences is the size of the
`time` axis, except for `InContextRegression`, whose axis is `row`.

### Memory and algorithms

```pycon
>>> from startorch.datasets.sequence import (
...     Adding,
...     Arithmetic,
...     Copy,
...     InductionHeads,
...     KeyValueRecall,
...     ModularArithmetic,
...     MultiHopRecall,
...     Reverse,
...     SortTask,
...     StackOperations,
...     StateTracking,
... )
>>> tasks = [
...     Adding(),
...     Arithmetic(),
...     Copy(num_symbols=8),
...     InductionHeads(period=4),
...     KeyValueRecall(num_pairs=2),
...     ModularArithmetic(modulus=11),
...     MultiHopRecall(num_pairs=3),
...     Reverse(num_symbols=8),
...     SortTask(num_symbols=8),
...     StackOperations(),
...     StateTracking(),
... ]
>>> all("target" in task.sample(2, sizes={"time": 16}, rng=1) for task in tasks)
True

```

### Formal languages

```pycon
>>> from startorch.datasets.sequence import (
...     ContextFreeGrammar,
...     NGram,
...     Palindromes,
...     Parentheses,
...     RegularGrammar,
... )
>>> # a^n b^n, and the strings with an even number of the symbol 1
>>> grammar = ContextFreeGrammar([("S", ["a", "S", "b"], 1.0), ("S", ["a", "b"], 1.0)])
>>> parity = RegularGrammar([[0, 1], [1, 0]], accepting=[0])
>>> tasks = [grammar, parity, NGram(num_tokens=5, seed=1), Palindromes(), Parentheses()]
>>> all("target" in task.sample(2, sizes={"time": 8}, rng=1) for task in tasks)
True

```

### Composition and in-context learning

`FunctionComposition` holds out pairs of functions for the test split. `InContextRegression` has
new weights in every sequence.

```pycon
>>> from startorch.datasets.sequence import FunctionComposition, InContextRegression
>>> test = FunctionComposition(split="test", seed=1)
>>> test.sample(4, sizes={"time": 6}, rng=1)["input"].shape
torch.Size([4, 6])
>>> sorted(InContextRegression().sample(2, sizes={"row": 5}, rng=1))
['feature', 'target', 'weights']

```

## Time series

The module is `startorch.datasets.timeseries`.

### Dynamical systems

```pycon
>>> from startorch.datasets.timeseries import (
...     SIR,
...     DoublePendulum,
...     LinearGaussianStateSpace,
...     Lorenz,
...     LotkaVolterra,
...     MackeyGlass,
...     VectorAutoRegressive,
... )
>>> datasets = [
...     SIR(),
...     DoublePendulum(),
...     LinearGaussianStateSpace([[1.0, 1.0], [0.0, 1.0]], [[1.0, 0.0]]),
...     Lorenz(),
...     LotkaVolterra(),
...     MackeyGlass(),
...     VectorAutoRegressive([[0.5, 0.4], [0.0, 0.5]]),
... ]
>>> all(
...     dataset.sample(2, sizes={"time": 5}, rng=1)["value"].shape[:2] == (2, 5) for dataset in datasets
... )
True

```

### Regimes, changes and anomalies

```pycon
>>> from startorch.datasets.timeseries import ChangePoints, RegimeSwitching, TimeSeriesAnomalies
>>> regimes = RegimeSwitching([[9, 1], [1, 9]], means=[-1.0, 1.0], stds=[0.1, 0.5])
>>> sorted(regimes.sample(2, sizes={"time": 5}, rng=1))
['state', 'value']
>>> "value" in ChangePoints().sample(2, sizes={"time": 20}, rng=1)
True
>>> TimeSeriesAnomalies().sample(2, sizes={"time": 50}, rng=1)["target"].shape
torch.Size([2, 50])

```

### Operations research

```pycon
>>> from startorch.datasets.timeseries import Inventory, Queue
>>> sorted(Inventory().sample(2, sizes={"time": 5}, rng=1))
['demand', 'order', 'stock']
>>> sorted(Queue().sample(2, sizes={"time": 5}, rng=1))
['inter_arrival_time', 'service_time', 'waiting_time']

```

## Causal studies and fairness

The datasets of `startorch.datasets.causal` give the truth that a real study does not observe,
such as the effect of the treatment for each example.

```pycon
>>> from startorch.datasets.causal import (
...     BiasedClassification,
...     InstrumentalVariable,
...     Mediation,
...     StaggeredAdoption,
...     TreatmentEffect,
... )
>>> sorted(TreatmentEffect(seed=1).sample(4, rng=1))
['effect', 'feature', 'target', 'treatment']
>>> sorted(InstrumentalVariable().sample(4, rng=1))
['instrument', 'target', 'treatment']
>>> sorted(Mediation(seed=1).sample(4, rng=1))
['direct_effect', 'feature', 'indirect_effect', 'mediator', 'target', 'treatment']
>>> panel = StaggeredAdoption(num_units=4).sample(2, sizes={"time": 12}, rng=1)
>>> panel["target"].shape, panel["adoption"].shape
(torch.Size([2, 12, 4]), torch.Size([2, 4]))
>>> sorted(BiasedClassification(seed=1).sample(4, rng=1))
['feature', 'merit_prob', 'sensitive', 'target']

```

## Events

`MarkedHawkes` gives the times and the types of events that excite each other. `CompetingRisks`
is a survival dataset with several causes of event.

```pycon
>>> from startorch.datasets.events import CompetingRisks, MarkedHawkes
>>> hawkes = MarkedHawkes([1.0, 0.5], [[0.2, 0.4], [0.0, 0.3]])
>>> sorted(hawkes.sample(2, sizes={"time": 5}, rng=1))
['mark', 'time']
>>> sorted(CompetingRisks(seed=1).sample(4, rng=1))
['event', 'feature', 'time']

```

## Graphs

The module is `startorch.datasets.graphs`. The random graphs take the number of nodes as the size
of the `node` axis. The processes on graphs take it as `num_nodes`.

```pycon
>>> from startorch.datasets.graphs import (
...     ErdosRenyi,
...     NetworkDiffusion,
...     NetworkSCM,
...     NetworkSIR,
...     PreferentialAttachment,
...     StochasticBlockModel,
... )
>>> for graph in [ErdosRenyi(), PreferentialAttachment(), StochasticBlockModel(seed=1)]:
...     print(graph.sample(2, sizes={"node": 6}, rng=1)["adjacency"].shape)
torch.Size([2, 6, 6])
torch.Size([2, 6, 6])
torch.Size([2, 6, 6])
>>> NetworkSIR(num_nodes=5).sample(2, sizes={"time": 8}, rng=1)["state"].shape
torch.Size([2, 8, 5])
>>> NetworkDiffusion(num_nodes=5).sample(2, sizes={"time": 8}, rng=1)["value"].shape
torch.Size([2, 8, 5])
>>> NetworkSCM(num_nodes=5).sample(2, rng=1)["value"].shape
torch.Size([2, 5])

```

## Decision problems

The module is `startorch.datasets.decision`. Each example is a task and a trajectory in it.

```pycon
>>> from startorch.datasets.decision import Bandit, GridWorld, RandomMDP
>>> Bandit(num_arms=4).sample(2, sizes={"time": 6}, rng=1)["reward"].shape
torch.Size([2, 6])
>>> GridWorld(size=3).sample(2, sizes={"time": 6}, rng=1)["goal"].shape
torch.Size([2])
>>> RandomMDP(num_states=4, num_actions=3).sample(2, sizes={"time": 6}, rng=1)["transition"].shape
torch.Size([2, 4, 3, 4])

```

## Relational data

`startorch.datasets.relational.UserItemEvents` gives three linked tables.

```pycon
>>> from startorch.datasets.relational import UserItemEvents
>>> database = UserItemEvents(num_users=5, seed=1).sample(2, sizes={"event": 7}, rng=1)
>>> database["user_feature"].shape, database["target"].shape
(torch.Size([2, 5, 4]), torch.Size([2, 7]))

```

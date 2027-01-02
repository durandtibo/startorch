# Dataset catalogue

Every dataset below is a model: `sample(num_examples, sizes=..., rng=...)` gives a dictionary of
tensors. The pages [Datasets](datasets.md) and [Querying a model](queries.md) show what you can do
with it. The [reference](../refs/datasets.md) documents every argument.

## Tabular data

The module is `startorch.datasets.tabular`.

### Classification

```pycon
>>> from startorch.datasets.tabular import (
...     blobs_classification,
...     checkerboard_classification,
...     circles_classification,
...     classification,
...     hypercube_classification,
...     mixed_table,
...     moons_classification,
...     multi_label,
...     sparse_parity,
...     spirals_classification,
...     make_uniform_blobs,
... )
>>> datasets = [
...     blobs_classification([[0.0, 0.0], [5.0, 5.0]]),
...     checkerboard_classification(),
...     circles_classification(noise_std=0.1),
...     classification(),
...     hypercube_classification(num_classes=3, feature_size=4),
...     moons_classification(noise_std=0.1),
...     multi_label(),
...     sparse_parity(),
...     spirals_classification(),
...     make_uniform_blobs(random_seed=1),
... ]
>>> all("target" in dataset.sample(4, rng=1) for dataset in datasets)
True
>>> sorted(mixed_table().sample(4, rng=1))
['categorical', 'numerical', 'target']

```

### Regression

```pycon
>>> from startorch.datasets.tabular import (
...     friedman1_regression,
...     friedman2_regression,
...     friedman3_regression,
...     hierarchical,
...     linear_regression,
...     sparse_uncorrelated,
...     make_uniform_linear_regression,
... )
>>> datasets = [
...     friedman1_regression(),
...     friedman2_regression(),
...     friedman3_regression(),
...     linear_regression(weights=[1.0, 2.0]),
...     sparse_uncorrelated(),
...     make_uniform_linear_regression(feature_size=20, random_seed=1),
... ]
>>> all(sorted(dataset.sample(4, rng=1)) == ["feature", "target"] for dataset in datasets)
True
>>> sorted(hierarchical().sample(4, rng=1))
['feature', 'group', 'target']

```

### Geometry, anomalies, recommendation and survival

```pycon
>>> from startorch.datasets.tabular import (
...     anomaly,
...     interactions,
...     ranking,
...     recommender_logs,
...     s_curve,
...     survival,
...     swiss_roll,
... )
>>> swiss_roll().sample(4, rng=1)["feature"].shape
torch.Size([4, 3])
>>> s_curve().sample(4, rng=1)["feature"].shape
torch.Size([4, 3])
>>> sorted(anomaly().sample(4, rng=1))
['feature', 'target']
>>> sorted(interactions().sample(4, rng=1))
['item', 'target', 'user']
>>> ranking().sample(4, rng=1)["feature"].shape
torch.Size([4, 10, 5])
>>> sorted(recommender_logs().sample(4, rng=1))
['item', 'propensity', 'relevance', 'target', 'user']
>>> sorted(survival().sample(4, rng=1))
['event', 'feature', 'time']

```

## Sequence tasks

The module is `startorch.datasets.sequence`. The length of the sequences is the size of the
`time` axis, except for `in_context_regression`, whose axis is `row`.

### Memory and algorithms

```pycon
>>> from startorch.datasets.sequence import (
...     adding,
...     arithmetic,
...     copy,
...     induction_heads,
...     key_value_recall,
...     modular_arithmetic,
...     multi_hop_recall,
...     reverse,
...     sort_task,
...     stack_operations,
...     state_tracking,
... )
>>> tasks = [
...     adding(),
...     arithmetic(),
...     copy(num_symbols=8),
...     induction_heads(period=4),
...     key_value_recall(num_pairs=2),
...     modular_arithmetic(modulus=11),
...     multi_hop_recall(num_pairs=3),
...     reverse(num_symbols=8),
...     sort_task(num_symbols=8),
...     stack_operations(),
...     state_tracking(),
... ]
>>> all("target" in task.sample(2, sizes={"time": 16}, rng=1) for task in tasks)
True

```

### Formal languages

```pycon
>>> from startorch.datasets.sequence import (
...     context_free_grammar,
...     ngram,
...     palindromes,
...     parentheses,
...     regular_grammar,
... )
>>> # a^n b^n, and the strings with an even number of the symbol 1
>>> grammar = context_free_grammar([("S", ["a", "S", "b"], 1.0), ("S", ["a", "b"], 1.0)])
>>> parity = regular_grammar([[0, 1], [1, 0]], accepting=[0])
>>> tasks = [grammar, parity, ngram(num_tokens=5), palindromes(), parentheses()]
>>> all("target" in task.sample(2, sizes={"time": 8}, rng=1) for task in tasks)
True

```

### Composition and in-context learning

`function_composition` holds out pairs of functions for the test split. `in_context_regression` has
new weights in every sequence.

```pycon
>>> from startorch.datasets.sequence import function_composition, in_context_regression
>>> test = function_composition(split="test")
>>> test.sample(4, sizes={"time": 6}, rng=1)["input"].shape
torch.Size([4, 6])
>>> sorted(in_context_regression().sample(2, sizes={"row": 5}, rng=1))
['feature', 'target', 'weights']

```

## Time series

The module is `startorch.datasets.timeseries`.

### Dynamical systems

```pycon
>>> from startorch.datasets.timeseries import (
...     sir,
...     double_pendulum,
...     linear_gaussian_state_space,
...     lorenz,
...     lotka_volterra,
...     mackey_glass,
...     vector_auto_regressive,
... )
>>> datasets = [
...     sir(),
...     double_pendulum(),
...     linear_gaussian_state_space([[1.0, 1.0], [0.0, 1.0]], [[1.0, 0.0]]),
...     lorenz(),
...     lotka_volterra(),
...     mackey_glass(),
...     vector_auto_regressive([[0.5, 0.4], [0.0, 0.5]]),
... ]
>>> all(
...     dataset.sample(2, sizes={"time": 5}, rng=1)["value"].shape[:2] == (2, 5) for dataset in datasets
... )
True

```

### Regimes, changes and anomalies

```pycon
>>> from startorch.datasets.timeseries import change_points, regime_switching, time_series_anomalies
>>> regimes = regime_switching([[9, 1], [1, 9]], means=[-1.0, 1.0], stds=[0.1, 0.5])
>>> sorted(regimes.sample(2, sizes={"time": 5}, rng=1))
['state', 'value']
>>> "value" in change_points().sample(2, sizes={"time": 20}, rng=1)
True
>>> time_series_anomalies().sample(2, sizes={"time": 50}, rng=1)["target"].shape
torch.Size([2, 50])

```

### Operations research

```pycon
>>> from startorch.datasets.timeseries import inventory, queue
>>> sorted(inventory().sample(2, sizes={"time": 5}, rng=1))
['demand', 'order', 'stock']
>>> sorted(queue().sample(2, sizes={"time": 5}, rng=1))
['inter_arrival_time', 'service_time', 'waiting_time']

```

## Causal studies and fairness

The datasets of `startorch.datasets.causal` give the truth that a real study does not observe,
such as the effect of the treatment for each example.

```pycon
>>> from startorch.datasets.causal import (
...     biased_classification,
...     instrumental_variable,
...     mediation,
...     staggered_adoption,
...     treatment_effect,
... )
>>> sorted(treatment_effect().sample(4, rng=1))
['effect', 'feature', 'target', 'treatment']
>>> sorted(instrumental_variable().sample(4, rng=1))
['instrument', 'target', 'treatment']
>>> sorted(mediation().sample(4, rng=1))
['direct_effect', 'feature', 'indirect_effect', 'mediator', 'target', 'treatment']
>>> panel = staggered_adoption(num_units=4).sample(2, sizes={"time": 12}, rng=1)
>>> panel["target"].shape, panel["adoption"].shape
(torch.Size([2, 12, 4]), torch.Size([2, 4]))
>>> sorted(biased_classification().sample(4, rng=1))
['feature', 'merit_prob', 'sensitive', 'target']

```

## Events

`marked_hawkes` gives the times and the types of events that excite each other. `competing_risks`
is a survival dataset with several causes of event.

```pycon
>>> from startorch.datasets.events import competing_risks, marked_hawkes
>>> hawkes = marked_hawkes([1.0, 0.5], [[0.2, 0.4], [0.0, 0.3]])
>>> sorted(hawkes.sample(2, sizes={"time": 5}, rng=1))
['mark', 'time']
>>> sorted(competing_risks().sample(4, rng=1))
['event', 'feature', 'time']

```

`function_composition`, `multi_hop_recall`, `stack_operations` and `state_tracking` can also give
their intermediate steps, and `share_vocabulary` moves the tokens of several tasks into one
vocabulary:

```pycon
>>> from startorch.datasets.sequence import multi_hop_recall, share_vocabulary, state_tracking
>>> batch = state_tracking(num_objects=5, num_swaps=4, scratchpad=True).sample(
...     2, sizes={"time": 12}, rng=1
... )
>>> batch["scratchpad"].shape
torch.Size([2, 4, 5])
>>> tasks = share_vocabulary(
...     {"hops": multi_hop_recall(num_keys=16), "state": state_tracking(num_objects=5)}
... )
>>> tasks["state"].schema["input"].categories
22

```

## Temporal causal graphs

`datasets.causal.temporal_causal_graph` gives time series on a random graph of lagged effects,
with the true graph, shared by the examples of a task:

```pycon
>>> from startorch.datasets.causal import temporal_causal_graph
>>> batch = temporal_causal_graph(num_nodes=4, max_lag=2).sample(8, sizes={"time": 20}, rng=1)
>>> batch["adjacency"].shape, batch["value"].shape
(torch.Size([8, 2, 4, 4]), torch.Size([8, 20, 4]))

```

## Retail demand

`datasets.timeseries.retail_demand` gives the daily sales of the items of stores, with promotions,
stock-outs and the true price elasticity of each item, shared by the stores of a task:

```pycon
>>> from startorch.datasets.timeseries import retail_demand
>>> batch = retail_demand(num_items=6).sample(4, sizes={"time": 28}, rng=1)
>>> batch["target"].shape, batch["elasticity"].shape
(torch.Size([4, 28, 6]), torch.Size([4, 6]))

```

## Irregular and multi-rate series

`datasets.timeseries.irregular_series` gives series sampled at irregular times and at several
rates, whose missing values are informative:

```pycon
>>> from startorch.datasets.timeseries import irregular_series
>>> batch = irregular_series(num_series=3).sample(4, sizes={"time": 20}, rng=1)
>>> batch["input"].shape, batch["observed"].shape, batch["timestamp"].shape
(torch.Size([4, 20, 3]), torch.Size([4, 20, 3]), torch.Size([4, 20]))

```

## In-context function classes

`datasets.sequence.in_context_function` gives in-context regression where the function of each
sequence is linear, sparse, a tree, a Gaussian process or a network:

```pycon
>>> from startorch.datasets.sequence import in_context_function
>>> batch = in_context_function(function_class="gp").sample(4, sizes={"row": 10}, rng=1)
>>> batch["feature"].shape, batch["target"].shape
(torch.Size([4, 10, 5]), torch.Size([4, 10]))

```

## Causal queries

`datasets.causal.causal_queries` gives observations of a random linear structural causal model,
shared by the examples of a task, with an interventional and a counterfactual query:

```pycon
>>> from startorch.datasets.causal import causal_queries
>>> batch = causal_queries(num_nodes=4).sample(8, rng=1)
>>> batch["observation"].shape, batch["counterfactual"].shape
(torch.Size([8, 4]), torch.Size([8]))

```

## Contextual bandits, partial observation and games

`datasets.decision` also gives contextual bandits, partially observed Markov decision processes
with their exact belief, and repeated zero-sum matrix games with their equilibrium. The equilibrium
is computed exactly, by support enumeration, so the games have at most 6 actions:

```pycon
>>> from startorch.datasets.decision import contextual_bandit, matrix_game, partially_observed_mdp
>>> contextual_bandit().sample(4, sizes={"time": 6}, rng=1)["optimal_action"].shape
torch.Size([4, 6])
>>> partially_observed_mdp().sample(4, sizes={"time": 6}, rng=1)["belief"].shape
torch.Size([4, 6, 4])
>>> matrix_game().sample(4, sizes={"time": 6}, rng=1)["strategy"].shape
torch.Size([4, 2, 3])

```

## Reasoning

The module is `startorch.datasets.reasoning`. Each problem comes with its solution.

```pycon
>>> from startorch.datasets.reasoning import (
...     boolean_circuit,
...     graph_connectivity,
...     k_sat,
...     shortest_path,
...     topological_order,
... )
>>> for task in [graph_connectivity(), shortest_path(), topological_order()]:
...     print(task.sample(2, rng=1)["target"].shape)
torch.Size([2, 10])
torch.Size([2, 10])
torch.Size([2, 10])
>>> boolean_circuit(num_inputs=4, num_gates=8).sample(2, rng=1)["target"].shape
torch.Size([2, 12])
>>> k_sat(num_variables=8, num_clauses=34).sample(2, rng=1)["solution"].shape
torch.Size([2, 8])

```

## Graphs

The module is `startorch.datasets.graphs`. The random graphs take the number of nodes as the size
of the `node` axis. The processes on graphs take it as `num_nodes`.

```pycon
>>> from startorch.datasets.graphs import (
...     erdos_renyi,
...     network_diffusion,
...     network_scm,
...     network_sir,
...     preferential_attachment,
...     stochastic_block_model,
... )
>>> for graph in [erdos_renyi(), preferential_attachment(), stochastic_block_model()]:
...     print(graph.sample(2, sizes={"node": 6}, rng=1)["adjacency"].shape)
torch.Size([2, 6, 6])
torch.Size([2, 6, 6])
torch.Size([2, 6, 6])
>>> network_sir(num_nodes=5).sample(2, sizes={"time": 8}, rng=1)["state"].shape
torch.Size([2, 8, 5])
>>> network_diffusion(num_nodes=5).sample(2, sizes={"time": 8}, rng=1)["value"].shape
torch.Size([2, 8, 5])
>>> network_scm(num_nodes=5).sample(2, rng=1)["value"].shape
torch.Size([2, 5])

```

## Decision problems

The module is `startorch.datasets.decision`. Each example is a task and a trajectory in it.

```pycon
>>> from startorch.datasets.decision import bandit, grid_world, random_mdp
>>> bandit(num_arms=4).sample(2, sizes={"time": 6}, rng=1)["reward"].shape
torch.Size([2, 6])
>>> grid_world(size=3).sample(2, sizes={"time": 6}, rng=1)["goal"].shape
torch.Size([2])
>>> random_mdp(num_states=4, num_actions=3).sample(2, sizes={"time": 6}, rng=1)["transition"].shape
torch.Size([2, 4, 3, 4])

```

## Relational data

`startorch.datasets.relational.user_item_events` gives three linked tables.

```pycon
>>> from startorch.datasets.relational import user_item_events
>>> database = user_item_events(num_users=5).sample(2, sizes={"event": 7}, rng=1)
>>> database["user_feature"].shape, database["target"].shape
(torch.Size([2, 5, 4]), torch.Size([2, 7]))

```

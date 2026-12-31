r"""Check that a constant parameter that is not finite is rejected at
construction, for every generator."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest

from startorch import compose, example, op, sequence, tensor

if TYPE_CHECKING:
    from collections.abc import Callable

NAN = math.nan
UNIFORM = tensor.Uniform()
FIELDS = compose.Graph({"a": UNIFORM})
AR = {"value": 1.0, "coefficient": 1.0, "noise": 0.0, "order": 1, "max_abs_value": 1.0}

# Each entry builds a generator with ``nan`` for one constant numeric argument.
CASES: dict[str, Callable[[], object]] = {
    "tensor.AsinhUniform.low": lambda: tensor.AsinhUniform(NAN, 1.0),
    "tensor.AsinhUniform.high": lambda: tensor.AsinhUniform(0.0, NAN),
    "tensor.Cauchy.loc": lambda: tensor.Cauchy(loc=NAN),
    "tensor.Cauchy.scale": lambda: tensor.Cauchy(scale=NAN),
    "tensor.Cauchy.min_value": lambda: tensor.Cauchy(min_value=NAN),
    "tensor.Cauchy.max_value": lambda: tensor.Cauchy(max_value=NAN),
    "compose.Choice.weights": lambda: compose.Choice([1.0], weights=[NAN]),
    "tensor.Exponential.rate": lambda: tensor.Exponential(rate=NAN),
    "tensor.Exponential.min_value": lambda: tensor.Exponential(min_value=NAN),
    "tensor.Exponential.max_value": lambda: tensor.Exponential(max_value=NAN),
    "tensor.HalfCauchy.scale": lambda: tensor.HalfCauchy(scale=NAN),
    "tensor.HalfCauchy.min_value": lambda: tensor.HalfCauchy(min_value=NAN),
    "tensor.HalfCauchy.max_value": lambda: tensor.HalfCauchy(max_value=NAN),
    "tensor.HalfNormal.std": lambda: tensor.HalfNormal(std=NAN),
    "tensor.HalfNormal.min_value": lambda: tensor.HalfNormal(min_value=NAN),
    "tensor.HalfNormal.max_value": lambda: tensor.HalfNormal(max_value=NAN),
    "tensor.Integer.low": lambda: tensor.Integer(NAN, 1),
    "tensor.Integer.high": lambda: tensor.Integer(0, NAN),
    "tensor.LogNormal.mean": lambda: tensor.LogNormal(mean=NAN),
    "tensor.LogNormal.std": lambda: tensor.LogNormal(std=NAN),
    "tensor.LogNormal.min_value": lambda: tensor.LogNormal(min_value=NAN),
    "tensor.LogNormal.max_value": lambda: tensor.LogNormal(max_value=NAN),
    "tensor.LogUniform.low": lambda: tensor.LogUniform(NAN, 1.0),
    "tensor.LogUniform.high": lambda: tensor.LogUniform(1.0, NAN),
    "tensor.Multinomial.weights": lambda: tensor.Multinomial([NAN]),
    "tensor.Normal.mean": lambda: tensor.Normal(mean=NAN),
    "tensor.Normal.std": lambda: tensor.Normal(std=NAN),
    "tensor.Normal.min_value": lambda: tensor.Normal(min_value=NAN),
    "tensor.Normal.max_value": lambda: tensor.Normal(max_value=NAN),
    "tensor.Poisson.rate": lambda: tensor.Poisson(rate=NAN),
    "tensor.Shaped.feature_size": lambda: tensor.Shaped(UNIFORM, NAN),
    "tensor.Uniform.low": lambda: tensor.Uniform(low=NAN),
    "tensor.Uniform.high": lambda: tensor.Uniform(high=NAN),
    "sequence.AutoRegressive.value": lambda: sequence.AutoRegressive(**AR | {"value": NAN}),
    "sequence.AutoRegressive.coefficient": lambda: sequence.AutoRegressive(
        **AR | {"coefficient": NAN}
    ),
    "sequence.AutoRegressive.noise": lambda: sequence.AutoRegressive(**AR | {"noise": NAN}),
    "sequence.AutoRegressive.order": lambda: sequence.AutoRegressive(**AR | {"order": NAN}),
    "sequence.AutoRegressive.max_abs_value": lambda: sequence.AutoRegressive(
        **AR | {"max_abs_value": NAN}
    ),
    "sequence.AutoRegressive.warmup": lambda: sequence.AutoRegressive(**AR, warmup=NAN),
    "compose.Cat.changepoints": lambda: compose.Cat([1.0, 2.0], changepoints=[NAN]),
    "sequence.Markov.transition": lambda: sequence.Markov([[NAN]]),
    "sequence.Markov.init": lambda: sequence.Markov([[1.0]], init=[NAN]),
    "sequence.Markov.num_states": lambda: sequence.Markov(UNIFORM, num_states=NAN),
    "compose.Periodic.period": lambda: compose.Periodic(UNIFORM, period=NAN),
    "sequence.Wiener.std": lambda: sequence.Wiener(std=NAN),
    "example.tabular.BlobsClassification.centers": lambda: example.tabular.BlobsClassification(
        [[NAN]]
    ),
    "example.tabular.BlobsClassification.cluster_std": lambda: example.tabular.BlobsClassification(
        [[0.0]], cluster_std=NAN
    ),
    "compose.Choice.weights.batch": lambda: compose.Choice([FIELDS], weights=[NAN]),
    "example.tabular.CirclesClassification.noise_std": lambda: (
        example.tabular.CirclesClassification(noise_std=NAN)
    ),
    "example.tabular.CirclesClassification.factor": lambda: example.tabular.CirclesClassification(
        factor=NAN
    ),
    "example.tabular.CirclesClassification.ratio": lambda: example.tabular.CirclesClassification(
        ratio=NAN
    ),
    "example.tabular.Friedman1Regression.feature_size": lambda: example.tabular.Friedman1Regression(
        feature_size=NAN
    ),
    "example.tabular.Friedman1Regression.noise_std": lambda: example.tabular.Friedman1Regression(
        noise_std=NAN
    ),
    "example.tabular.Friedman2Regression.feature_size": lambda: example.tabular.Friedman2Regression(
        feature_size=NAN
    ),
    "example.tabular.Friedman2Regression.noise_std": lambda: example.tabular.Friedman2Regression(
        noise_std=NAN
    ),
    "example.tabular.Friedman3Regression.feature_size": lambda: example.tabular.Friedman3Regression(
        feature_size=NAN
    ),
    "example.tabular.Friedman3Regression.noise_std": lambda: example.tabular.Friedman3Regression(
        noise_std=NAN
    ),
    "example.tabular.HypercubeClassification.num_classes": lambda: (
        example.tabular.HypercubeClassification(num_classes=NAN)
    ),
    "example.tabular.HypercubeClassification.feature_size": lambda: (
        example.tabular.HypercubeClassification(feature_size=NAN)
    ),
    "example.tabular.HypercubeClassification.noise_std": lambda: (
        example.tabular.HypercubeClassification(noise_std=NAN)
    ),
    "example.tabular.LinearRegression.weights": lambda: example.tabular.LinearRegression(
        weights=[NAN]
    ),
    "example.tabular.LinearRegression.bias": lambda: example.tabular.LinearRegression(
        weights=[1.0], bias=NAN
    ),
    "example.tabular.LinearRegression.noise_std": lambda: example.tabular.LinearRegression(
        weights=[1.0], noise_std=NAN
    ),
    "example.tabular.MoonsClassification.noise_std": lambda: example.tabular.MoonsClassification(
        noise_std=NAN
    ),
    "example.tabular.MoonsClassification.ratio": lambda: example.tabular.MoonsClassification(
        ratio=NAN
    ),
    "compose.Periodic.period.batch": lambda: compose.Periodic(FIELDS, period=NAN),
    "example.tabular.SparseUncorrelated.feature_size": lambda: example.tabular.SparseUncorrelated(
        feature_size=NAN
    ),
    "example.tabular.SparseUncorrelated.noise_std": lambda: example.tabular.SparseUncorrelated(
        noise_std=NAN
    ),
    "example.tabular.SwissRoll.noise_std": lambda: example.tabular.SwissRoll(noise_std=NAN),
    "example.tabular.SwissRoll.spin": lambda: example.tabular.SwissRoll(spin=NAN),
    "compose.VariableLength.seq_len": lambda: compose.VariableLength(FIELDS, seq_len=NAN),
    "tensor.Bernoulli.prob": lambda: tensor.Bernoulli(prob=NAN),
    "tensor.Binomial.num_trials": lambda: tensor.Binomial(num_trials=NAN),
    "tensor.Binomial.prob": lambda: tensor.Binomial(prob=NAN),
    "tensor.NegativeBinomial.num_successes": lambda: tensor.NegativeBinomial(num_successes=NAN),
    "tensor.NegativeBinomial.prob": lambda: tensor.NegativeBinomial(prob=NAN),
    "tensor.Beta.alpha": lambda: tensor.Beta(alpha=NAN),
    "tensor.Beta.beta": lambda: tensor.Beta(beta=NAN),
    "tensor.Gamma.concentration": lambda: tensor.Gamma(concentration=NAN),
    "tensor.Gamma.rate": lambda: tensor.Gamma(rate=NAN),
    "tensor.StudentT.df": lambda: tensor.StudentT(df=NAN),
    "tensor.StudentT.loc": lambda: tensor.StudentT(loc=NAN),
    "tensor.StudentT.scale": lambda: tensor.StudentT(scale=NAN),
    "tensor.Laplace.loc": lambda: tensor.Laplace(loc=NAN),
    "tensor.Laplace.scale": lambda: tensor.Laplace(scale=NAN),
    "tensor.Laplace.min_value": lambda: tensor.Laplace(min_value=NAN),
    "tensor.Laplace.max_value": lambda: tensor.Laplace(max_value=NAN),
    "tensor.Weibull.concentration": lambda: tensor.Weibull(concentration=NAN),
    "tensor.Weibull.scale": lambda: tensor.Weibull(scale=NAN),
    "tensor.Weibull.min_value": lambda: tensor.Weibull(min_value=NAN),
    "tensor.Weibull.max_value": lambda: tensor.Weibull(max_value=NAN),
    "tensor.Pareto.concentration": lambda: tensor.Pareto(concentration=NAN),
    "tensor.Pareto.scale": lambda: tensor.Pareto(scale=NAN),
    "tensor.Pareto.min_value": lambda: tensor.Pareto(min_value=NAN),
    "tensor.Pareto.max_value": lambda: tensor.Pareto(max_value=NAN),
    "tensor.MultivariateNormal.mean": lambda: tensor.MultivariateNormal(mean=NAN),
    "tensor.MultivariateNormal.covariance": lambda: tensor.MultivariateNormal(covariance=NAN),
    "tensor.Dirichlet.concentration": lambda: tensor.Dirichlet(concentration=NAN),
    "tensor.LowRank.factor": lambda: tensor.LowRank(NAN, rank=1),
    "tensor.LowRank.mean": lambda: tensor.LowRank([[1.0]], mean=NAN),
    "tensor.LowRank.noise_std": lambda: tensor.LowRank([[1.0]], noise_std=NAN),
    "tensor.LowRank.rank": lambda: tensor.LowRank(UNIFORM, rank=NAN),
    "op.MissingValues.rate": lambda: op.MissingValues(NAN),
    "op.BlockMissing.num_blocks": lambda: op.BlockMissing(NAN, 1),
    "op.BlockMissing.length": lambda: op.BlockMissing(1, NAN),
    "op.Outliers.rate": lambda: op.Outliers(NAN, 1.0),
    "op.Outliers.scale": lambda: op.Outliers(0.1, NAN),
    "op.LabelNoise.num_classes": lambda: op.LabelNoise(NAN, 0.1),
    "op.LabelNoise.rate": lambda: op.LabelNoise(2, NAN),
    "op.Quantize.step": lambda: op.Quantize(NAN),
    "op.Clamp.min_value": lambda: op.Clamp(min_value=NAN),
    "op.Clamp.max_value": lambda: op.Clamp(max_value=NAN),
    "op.Pow.exponent": lambda: op.Pow(NAN),
    "op.Round.decimals": lambda: op.Round(decimals=NAN),
    "op.Logit.eps": lambda: op.Logit(eps=NAN),
    "op.Normalize.p": lambda: op.Normalize(p=NAN),
    "op.Normalize.dim": lambda: op.Normalize(dim=NAN),
    "op.MaskSquare.num_mask": lambda: op.MaskSquare(NAN),
    "op.Affine.in_size": lambda: op.Affine(NAN, 1, seed=1),
    "op.Affine.out_size": lambda: op.Affine(1, NAN, seed=1),
    "op.Affine.seed": lambda: op.Affine(1, 1, seed=NAN),
    "op.MLP.in_size": lambda: op.MLP(NAN, 1, 1, seed=1),
    "op.MLP.hidden_size": lambda: op.MLP(1, NAN, 1, seed=1),
    "op.MLP.out_size": lambda: op.MLP(1, 1, NAN, seed=1),
    "op.MLP.seed": lambda: op.MLP(1, 1, 1, seed=NAN),
    "op.Threshold.threshold": lambda: op.Threshold(NAN),
    "op.Select.index": lambda: op.Select(NAN),
    "op.Lookup.table": lambda: op.Lookup([[NAN]]),
    "example.tabular.Classification.num_classes": lambda: example.tabular.Classification(
        num_classes=NAN, seed=1
    ),
    "example.tabular.Classification.feature_size": lambda: example.tabular.Classification(
        feature_size=NAN, seed=1
    ),
    "example.tabular.Classification.informative_size": lambda: example.tabular.Classification(
        informative_size=NAN, seed=1
    ),
    "example.tabular.Classification.redundant_size": lambda: example.tabular.Classification(
        redundant_size=NAN, seed=1
    ),
    "example.tabular.Classification.class_sep": lambda: example.tabular.Classification(
        class_sep=NAN, seed=1
    ),
    "example.tabular.Classification.seed": lambda: example.tabular.Classification(seed=NAN),
    "example.tabular.Classification.weights": lambda: example.tabular.Classification(
        weights=[NAN, 1.0], seed=1
    ),
    "sequence.Arma.ar": lambda: sequence.Arma(ar=[NAN]),
    "sequence.Arma.ma": lambda: sequence.Arma(ma=[NAN]),
    "sequence.Arma.noise": lambda: sequence.Arma(noise=NAN),
    "sequence.Arma.warmup": lambda: sequence.Arma(warmup=NAN),
    "example.task.Copy.num_symbols": lambda: example.task.Copy(num_symbols=NAN),
    "example.task.Copy.min_length": lambda: example.task.Copy(min_length=NAN),
    "example.tabular.Survival.feature_size": lambda: example.tabular.Survival(
        feature_size=NAN, seed=1
    ),
    "example.tabular.Survival.shape": lambda: example.tabular.Survival(shape=NAN, seed=1),
    "example.tabular.Survival.scale": lambda: example.tabular.Survival(scale=NAN, seed=1),
    "example.tabular.Survival.censoring_scale": lambda: example.tabular.Survival(
        censoring_scale=NAN, seed=1
    ),
    "example.tabular.Survival.seed": lambda: example.tabular.Survival(seed=NAN),
    "sequence.PoissonProcess.rate": lambda: sequence.PoissonProcess(rate=NAN),
    "example.task.Parentheses.num_types": lambda: example.task.Parentheses(num_types=NAN),
    "example.task.Parentheses.min_pairs": lambda: example.task.Parentheses(min_pairs=NAN),
    "example.tabular.SpiralsClassification.num_turns": lambda: (
        example.tabular.SpiralsClassification(num_turns=NAN)
    ),
    "example.tabular.SpiralsClassification.noise_std": lambda: (
        example.tabular.SpiralsClassification(noise_std=NAN)
    ),
    "example.tabular.SpiralsClassification.ratio": lambda: example.tabular.SpiralsClassification(
        ratio=NAN
    ),
    "sequence.Garch.omega": lambda: sequence.Garch(omega=NAN),
    "sequence.Garch.alpha": lambda: sequence.Garch(alpha=NAN),
    "sequence.Garch.beta": lambda: sequence.Garch(beta=NAN),
    "sequence.Garch.warmup": lambda: sequence.Garch(warmup=NAN),
    "example.task.Reverse.num_symbols": lambda: example.task.Reverse(num_symbols=NAN),
    "example.task.Reverse.min_length": lambda: example.task.Reverse(min_length=NAN),
    "example.tabular.CheckerboardClassification.num_squares": lambda: (
        example.tabular.CheckerboardClassification(num_squares=NAN)
    ),
    "example.tabular.CheckerboardClassification.noise_std": lambda: (
        example.tabular.CheckerboardClassification(noise_std=NAN)
    ),
    "sequence.OrnsteinUhlenbeck.mean": lambda: sequence.OrnsteinUhlenbeck(mean=NAN),
    "sequence.OrnsteinUhlenbeck.theta": lambda: sequence.OrnsteinUhlenbeck(theta=NAN),
    "sequence.OrnsteinUhlenbeck.sigma": lambda: sequence.OrnsteinUhlenbeck(sigma=NAN),
    "sequence.OrnsteinUhlenbeck.dt": lambda: sequence.OrnsteinUhlenbeck(dt=NAN),
    "example.task.SortTask.num_symbols": lambda: example.task.SortTask(num_symbols=NAN),
    "example.task.SortTask.min_length": lambda: example.task.SortTask(min_length=NAN),
    "example.tabular.SCurve.noise_std": lambda: example.tabular.SCurve(noise_std=NAN),
    "sequence.ColoredNoise.exponent": lambda: sequence.ColoredNoise(exponent=NAN),
    "example.tabular.MultiLabel.num_labels": lambda: example.tabular.MultiLabel(
        num_labels=NAN, seed=1
    ),
    "example.tabular.MultiLabel.feature_size": lambda: example.tabular.MultiLabel(
        feature_size=NAN, seed=1
    ),
    "example.tabular.MultiLabel.scale": lambda: example.tabular.MultiLabel(scale=NAN, seed=1),
    "example.tabular.MultiLabel.seed": lambda: example.tabular.MultiLabel(seed=NAN),
    "sequence.LogisticMap.r": lambda: sequence.LogisticMap(r=NAN),
    "sequence.LogisticMap.warmup": lambda: sequence.LogisticMap(warmup=NAN),
    "example.task.Arithmetic.min_digits": lambda: example.task.Arithmetic(min_digits=NAN),
    "sequence.HawkesProcess.baseline": lambda: sequence.HawkesProcess(baseline=NAN),
    "sequence.HawkesProcess.branching": lambda: sequence.HawkesProcess(branching=NAN),
    "sequence.HawkesProcess.decay": lambda: sequence.HawkesProcess(decay=NAN),
    "example.tabular.Ranking.num_items": lambda: example.tabular.Ranking(num_items=NAN, seed=1),
    "example.tabular.Ranking.feature_size": lambda: example.tabular.Ranking(
        feature_size=NAN, seed=1
    ),
    "example.tabular.Ranking.num_levels": lambda: example.tabular.Ranking(num_levels=NAN, seed=1),
    "example.tabular.Ranking.noise_std": lambda: example.tabular.Ranking(noise_std=NAN, seed=1),
    "example.tabular.Ranking.seed": lambda: example.tabular.Ranking(seed=NAN),
    "example.timeseries.Lorenz.sigma": lambda: example.timeseries.Lorenz(sigma=NAN),
    "example.timeseries.Lorenz.rho": lambda: example.timeseries.Lorenz(rho=NAN),
    "example.timeseries.Lorenz.beta": lambda: example.timeseries.Lorenz(beta=NAN),
    "example.timeseries.Lorenz.dt": lambda: example.timeseries.Lorenz(dt=NAN),
    "example.timeseries.Lorenz.warmup": lambda: example.timeseries.Lorenz(warmup=NAN),
    "example.task.NGram.num_tokens": lambda: example.task.NGram(num_tokens=NAN, seed=1),
    "example.task.NGram.order": lambda: example.task.NGram(order=NAN, seed=1),
    "example.task.NGram.concentration": lambda: example.task.NGram(concentration=NAN, seed=1),
    "example.task.NGram.seed": lambda: example.task.NGram(seed=NAN),
    "example.tabular.Interactions.num_users": lambda: example.tabular.Interactions(
        num_users=NAN, seed=1
    ),
    "example.tabular.Interactions.num_items": lambda: example.tabular.Interactions(
        num_items=NAN, seed=1
    ),
    "example.tabular.Interactions.num_factors": lambda: example.tabular.Interactions(
        num_factors=NAN, seed=1
    ),
    "example.tabular.Interactions.noise_std": lambda: example.tabular.Interactions(
        noise_std=NAN, seed=1
    ),
    "example.tabular.Interactions.seed": lambda: example.tabular.Interactions(seed=NAN),
    "example.timeseries.VectorAutoRegressive.coefficients": lambda: (
        example.timeseries.VectorAutoRegressive([[NAN]])
    ),
    "example.timeseries.VectorAutoRegressive.noise_std": lambda: (
        example.timeseries.VectorAutoRegressive([[0.5]], noise_std=NAN)
    ),
    "example.timeseries.VectorAutoRegressive.warmup": lambda: (
        example.timeseries.VectorAutoRegressive([[0.5]], warmup=NAN)
    ),
    "example.task.KeyValueRecall.num_pairs": lambda: example.task.KeyValueRecall(num_pairs=NAN),
    "example.task.KeyValueRecall.num_keys": lambda: example.task.KeyValueRecall(num_keys=NAN),
    "example.task.KeyValueRecall.num_values": lambda: example.task.KeyValueRecall(num_values=NAN),
    "example.tabular.Anomaly.feature_size": lambda: example.tabular.Anomaly(
        feature_size=NAN, seed=1
    ),
    "example.tabular.Anomaly.latent_size": lambda: example.tabular.Anomaly(latent_size=NAN, seed=1),
    "example.tabular.Anomaly.rate": lambda: example.tabular.Anomaly(rate=NAN, seed=1),
    "example.tabular.Anomaly.scale": lambda: example.tabular.Anomaly(scale=NAN, seed=1),
    "example.tabular.Anomaly.seed": lambda: example.tabular.Anomaly(seed=NAN),
    "example.timeseries.ChangePoints.rate": lambda: example.timeseries.ChangePoints(rate=NAN),
    "example.timeseries.ChangePoints.level_std": lambda: example.timeseries.ChangePoints(
        level_std=NAN
    ),
    "example.timeseries.ChangePoints.noise_std": lambda: example.timeseries.ChangePoints(
        noise_std=NAN
    ),
}

# The classes without a numeric parameter: their arguments are data, children or flags.
WITHOUT_PARAMETER = {
    "compose": {"Map", "Merge", "Vanilla", "Graph", "Node"},
    "tensor": {"Eye", "Permutation"},
    "op": {
        "Cumsum",
        "Sort",
        "Abs",
        "Acosh",
        "Add",
        "Argmax",
        "Asinh",
        "Atanh",
        "Cast",
        "Ceil",
        "Cos",
        "Cosh",
        "Div",
        "Exp",
        "Expm1",
        "Floor",
        "Fmod",
        "Frac",
        "Linear",
        "Log",
        "Log1p",
        "Lut",
        "Mul",
        "Neg",
        "Rsqrt",
        "SampleExponential",
        "SamplePoisson",
        "Sequential",
        "Sigmoid",
        "Sin",
        "Sinc",
        "SineWave",
        "Sinh",
        "Sqrt",
        "Sub",
        "MatMul",
        "BroadcastOp",
        "Tan",
        "Tanh",
        "Atan",
        "Concat",
        "LessEqual",
        "Ndtr",
        "Stack",
        "Sum",
        "Where",
    },
    "sequence": {"Arange", "Constant"},
    "example": set(),
    "example.tabular": {"FlatExampleGenerator"},
    "example.task": {"Adding"},
    "example.timeseries": set(),
}


@pytest.mark.parametrize("name", CASES)
def test_nan_parameter_raises_at_construction(name: str) -> None:
    with pytest.raises(
        (TypeError, ValueError), match=r"nan|finite|integer|must be an int|weights|greater"
    ):
        CASES[name]()


@pytest.mark.parametrize(
    "module",
    [compose, op, tensor, sequence, example, example.tabular, example.task, example.timeseries],
)
def test_every_generator_is_checked(module: object) -> None:
    package = module.__name__.removeprefix("startorch.")
    # the names of the cases of a sub-package are not classes of its parent
    checked = {
        name.removeprefix(f"{package}.").split(".")[0]
        for name in CASES
        if name.startswith(f"{package}.")
    } - {"tabular", "task", "timeseries"}
    classes = {name for name in module.__all__ if isinstance(getattr(module, name), type)}
    assert classes == checked | WITHOUT_PARAMETER[package]

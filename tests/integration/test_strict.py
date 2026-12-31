r"""Check that a constant parameter that is not finite is rejected at
construction, for every generator."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest

from startorch import example, op, sequence, tensor

if TYPE_CHECKING:
    from collections.abc import Callable

NAN = math.nan
UNIFORM = tensor.Uniform()
FIELDS = example.Fields({"a": UNIFORM})
AR = {"value": 1.0, "coefficient": 1.0, "noise": 0.0, "order": 1, "max_abs_value": 1.0}

# Each entry builds a generator with ``nan`` for one constant numeric argument.
CASES: dict[str, Callable[[], object]] = {
    "tensor.AsinhUniform.low": lambda: tensor.AsinhUniform(NAN, 1.0),
    "tensor.AsinhUniform.high": lambda: tensor.AsinhUniform(0.0, NAN),
    "tensor.Cauchy.loc": lambda: tensor.Cauchy(loc=NAN),
    "tensor.Cauchy.scale": lambda: tensor.Cauchy(scale=NAN),
    "tensor.Cauchy.min_value": lambda: tensor.Cauchy(min_value=NAN),
    "tensor.Cauchy.max_value": lambda: tensor.Cauchy(max_value=NAN),
    "tensor.Choice.weights": lambda: tensor.Choice([1.0], weights=[NAN]),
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
    "tensor.Linear.slope": lambda: tensor.Linear(1.0, NAN, 0.0),
    "tensor.Linear.intercept": lambda: tensor.Linear(1.0, 1.0, NAN),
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
    "tensor.SineWave.frequency": lambda: tensor.SineWave(1.0, NAN, 0.0, 1.0),
    "tensor.SineWave.phase": lambda: tensor.SineWave(1.0, 1.0, NAN, 1.0),
    "tensor.SineWave.amplitude": lambda: tensor.SineWave(1.0, 1.0, 0.0, NAN),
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
    "sequence.Cat.changepoints": lambda: sequence.Cat([1.0, 2.0], changepoints=[NAN]),
    "sequence.Markov.transition": lambda: sequence.Markov([[NAN]]),
    "sequence.Markov.init": lambda: sequence.Markov([[1.0]], init=[NAN]),
    "sequence.Markov.num_states": lambda: sequence.Markov(UNIFORM, num_states=NAN),
    "sequence.Periodic.period": lambda: sequence.Periodic(UNIFORM, period=NAN),
    "sequence.Wiener.std": lambda: sequence.Wiener(std=NAN),
    "example.BlobsClassification.centers": lambda: example.BlobsClassification([[NAN]]),
    "example.BlobsClassification.cluster_std": lambda: example.BlobsClassification(
        [[0.0]], cluster_std=NAN
    ),
    "example.Choice.weights": lambda: example.Choice([FIELDS], weights=[NAN]),
    "example.CirclesClassification.noise_std": lambda: example.CirclesClassification(noise_std=NAN),
    "example.CirclesClassification.factor": lambda: example.CirclesClassification(factor=NAN),
    "example.CirclesClassification.ratio": lambda: example.CirclesClassification(ratio=NAN),
    "example.Friedman1Regression.feature_size": lambda: example.Friedman1Regression(
        feature_size=NAN
    ),
    "example.Friedman1Regression.noise_std": lambda: example.Friedman1Regression(noise_std=NAN),
    "example.Friedman2Regression.feature_size": lambda: example.Friedman2Regression(
        feature_size=NAN
    ),
    "example.Friedman2Regression.noise_std": lambda: example.Friedman2Regression(noise_std=NAN),
    "example.Friedman3Regression.feature_size": lambda: example.Friedman3Regression(
        feature_size=NAN
    ),
    "example.Friedman3Regression.noise_std": lambda: example.Friedman3Regression(noise_std=NAN),
    "example.HypercubeClassification.num_classes": lambda: example.HypercubeClassification(
        num_classes=NAN
    ),
    "example.HypercubeClassification.feature_size": lambda: example.HypercubeClassification(
        feature_size=NAN
    ),
    "example.HypercubeClassification.noise_std": lambda: example.HypercubeClassification(
        noise_std=NAN
    ),
    "example.LinearRegression.weights": lambda: example.LinearRegression(weights=[NAN]),
    "example.LinearRegression.bias": lambda: example.LinearRegression(weights=[1.0], bias=NAN),
    "example.LinearRegression.noise_std": lambda: example.LinearRegression(
        weights=[1.0], noise_std=NAN
    ),
    "example.MoonsClassification.noise_std": lambda: example.MoonsClassification(noise_std=NAN),
    "example.MoonsClassification.ratio": lambda: example.MoonsClassification(ratio=NAN),
    "example.Periodic.period": lambda: example.Periodic(FIELDS, period=NAN),
    "example.SparseUncorrelated.feature_size": lambda: example.SparseUncorrelated(feature_size=NAN),
    "example.SparseUncorrelated.noise_std": lambda: example.SparseUncorrelated(noise_std=NAN),
    "example.SwissRoll.noise_std": lambda: example.SwissRoll(noise_std=NAN),
    "example.SwissRoll.spin": lambda: example.SwissRoll(spin=NAN),
    "example.VariableLength.seq_len": lambda: example.VariableLength(FIELDS, seq_len=NAN),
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
    "op.Clamp.min_value": lambda: op.Clamp(min_value=NAN),
    "op.Clamp.max_value": lambda: op.Clamp(max_value=NAN),
    "op.Pow.exponent": lambda: op.Pow(NAN),
    "op.Round.decimals": lambda: op.Round(decimals=NAN),
    "op.Logit.eps": lambda: op.Logit(eps=NAN),
    "op.Normalize.p": lambda: op.Normalize(p=NAN),
    "op.Normalize.dim": lambda: op.Normalize(dim=NAN),
    "op.MaskSquare.num_mask": lambda: op.MaskSquare(NAN),
    "op.Affine.in_size": lambda: op.Affine(NAN, 1),
    "op.Affine.out_size": lambda: op.Affine(1, NAN),
    "op.Affine.seed": lambda: op.Affine(1, 1, seed=NAN),
    "op.MLP.in_size": lambda: op.MLP(NAN, 1, 1),
    "op.MLP.hidden_size": lambda: op.MLP(1, NAN, 1),
    "op.MLP.out_size": lambda: op.MLP(1, 1, NAN),
    "op.MLP.seed": lambda: op.MLP(1, 1, 1, seed=NAN),
    "op.Threshold.threshold": lambda: op.Threshold(NAN),
    "op.Lookup.table": lambda: op.Lookup([[NAN]]),
    "example.Classification.num_classes": lambda: example.Classification(num_classes=NAN),
    "example.Classification.feature_size": lambda: example.Classification(feature_size=NAN),
    "example.Classification.informative_size": lambda: example.Classification(informative_size=NAN),
    "example.Classification.redundant_size": lambda: example.Classification(redundant_size=NAN),
    "example.Classification.class_sep": lambda: example.Classification(class_sep=NAN),
    "example.Classification.seed": lambda: example.Classification(seed=NAN),
    "example.Classification.weights": lambda: example.Classification(weights=[NAN, 1.0]),
    "sequence.Arma.ar": lambda: sequence.Arma(ar=[NAN]),
    "sequence.Arma.ma": lambda: sequence.Arma(ma=[NAN]),
    "sequence.Arma.noise": lambda: sequence.Arma(noise=NAN),
    "sequence.Arma.warmup": lambda: sequence.Arma(warmup=NAN),
    "example.Copy.num_symbols": lambda: example.Copy(num_symbols=NAN),
    "example.Copy.min_length": lambda: example.Copy(min_length=NAN),
    "example.Survival.feature_size": lambda: example.Survival(feature_size=NAN),
    "example.Survival.shape": lambda: example.Survival(shape=NAN),
    "example.Survival.scale": lambda: example.Survival(scale=NAN),
    "example.Survival.censoring_scale": lambda: example.Survival(censoring_scale=NAN),
    "example.Survival.seed": lambda: example.Survival(seed=NAN),
    "sequence.PoissonProcess.rate": lambda: sequence.PoissonProcess(rate=NAN),
    "example.Parentheses.num_types": lambda: example.Parentheses(num_types=NAN),
    "example.Parentheses.min_pairs": lambda: example.Parentheses(min_pairs=NAN),
    "example.SpiralsClassification.num_turns": lambda: example.SpiralsClassification(num_turns=NAN),
    "example.SpiralsClassification.noise_std": lambda: example.SpiralsClassification(noise_std=NAN),
    "example.SpiralsClassification.ratio": lambda: example.SpiralsClassification(ratio=NAN),
    "sequence.Garch.omega": lambda: sequence.Garch(omega=NAN),
    "sequence.Garch.alpha": lambda: sequence.Garch(alpha=NAN),
    "sequence.Garch.beta": lambda: sequence.Garch(beta=NAN),
    "sequence.Garch.warmup": lambda: sequence.Garch(warmup=NAN),
    "example.Reverse.num_symbols": lambda: example.Reverse(num_symbols=NAN),
    "example.Reverse.min_length": lambda: example.Reverse(min_length=NAN),
    "example.CheckerboardClassification.num_squares": lambda: example.CheckerboardClassification(
        num_squares=NAN
    ),
    "example.CheckerboardClassification.noise_std": lambda: example.CheckerboardClassification(
        noise_std=NAN
    ),
    "sequence.OrnsteinUhlenbeck.mean": lambda: sequence.OrnsteinUhlenbeck(mean=NAN),
    "sequence.OrnsteinUhlenbeck.theta": lambda: sequence.OrnsteinUhlenbeck(theta=NAN),
    "sequence.OrnsteinUhlenbeck.sigma": lambda: sequence.OrnsteinUhlenbeck(sigma=NAN),
    "sequence.OrnsteinUhlenbeck.dt": lambda: sequence.OrnsteinUhlenbeck(dt=NAN),
    "example.SortTask.num_symbols": lambda: example.SortTask(num_symbols=NAN),
    "example.SortTask.min_length": lambda: example.SortTask(min_length=NAN),
    "example.SCurve.noise_std": lambda: example.SCurve(noise_std=NAN),
    "sequence.ColoredNoise.exponent": lambda: sequence.ColoredNoise(exponent=NAN),
    "example.MultiLabel.num_labels": lambda: example.MultiLabel(num_labels=NAN),
    "example.MultiLabel.feature_size": lambda: example.MultiLabel(feature_size=NAN),
    "example.MultiLabel.scale": lambda: example.MultiLabel(scale=NAN),
    "example.MultiLabel.seed": lambda: example.MultiLabel(seed=NAN),
    "sequence.LogisticMap.r": lambda: sequence.LogisticMap(r=NAN),
    "sequence.LogisticMap.warmup": lambda: sequence.LogisticMap(warmup=NAN),
    "example.Arithmetic.min_digits": lambda: example.Arithmetic(min_digits=NAN),
    "sequence.HawkesProcess.baseline": lambda: sequence.HawkesProcess(baseline=NAN),
    "sequence.HawkesProcess.branching": lambda: sequence.HawkesProcess(branching=NAN),
    "sequence.HawkesProcess.decay": lambda: sequence.HawkesProcess(decay=NAN),
    "example.Ranking.num_items": lambda: example.Ranking(num_items=NAN),
    "example.Ranking.feature_size": lambda: example.Ranking(feature_size=NAN),
    "example.Ranking.num_levels": lambda: example.Ranking(num_levels=NAN),
    "example.Ranking.noise_std": lambda: example.Ranking(noise_std=NAN),
    "example.Ranking.seed": lambda: example.Ranking(seed=NAN),
    "example.Lorenz.sigma": lambda: example.Lorenz(sigma=NAN),
    "example.Lorenz.rho": lambda: example.Lorenz(rho=NAN),
    "example.Lorenz.beta": lambda: example.Lorenz(beta=NAN),
    "example.Lorenz.dt": lambda: example.Lorenz(dt=NAN),
    "example.Lorenz.warmup": lambda: example.Lorenz(warmup=NAN),
    "example.NGram.num_tokens": lambda: example.NGram(num_tokens=NAN),
    "example.NGram.order": lambda: example.NGram(order=NAN),
    "example.NGram.concentration": lambda: example.NGram(concentration=NAN),
    "example.NGram.seed": lambda: example.NGram(seed=NAN),
    "example.Interactions.num_users": lambda: example.Interactions(num_users=NAN),
    "example.Interactions.num_items": lambda: example.Interactions(num_items=NAN),
    "example.Interactions.num_factors": lambda: example.Interactions(num_factors=NAN),
    "example.Interactions.noise_std": lambda: example.Interactions(noise_std=NAN),
    "example.Interactions.seed": lambda: example.Interactions(seed=NAN),
    "example.VectorAutoRegressive.coefficients": lambda: example.VectorAutoRegressive([[NAN]]),
    "example.VectorAutoRegressive.noise_std": lambda: example.VectorAutoRegressive(
        [[0.5]], noise_std=NAN
    ),
    "example.VectorAutoRegressive.warmup": lambda: example.VectorAutoRegressive(
        [[0.5]], warmup=NAN
    ),
    "example.KeyValueRecall.num_pairs": lambda: example.KeyValueRecall(num_pairs=NAN),
    "example.KeyValueRecall.num_keys": lambda: example.KeyValueRecall(num_keys=NAN),
    "example.KeyValueRecall.num_values": lambda: example.KeyValueRecall(num_values=NAN),
    "example.Anomaly.feature_size": lambda: example.Anomaly(feature_size=NAN),
    "example.Anomaly.latent_size": lambda: example.Anomaly(latent_size=NAN),
    "example.Anomaly.rate": lambda: example.Anomaly(rate=NAN),
    "example.Anomaly.scale": lambda: example.Anomaly(scale=NAN),
    "example.Anomaly.seed": lambda: example.Anomaly(seed=NAN),
    "example.ChangePoints.rate": lambda: example.ChangePoints(rate=NAN),
    "example.ChangePoints.level_std": lambda: example.ChangePoints(level_std=NAN),
    "example.ChangePoints.noise_std": lambda: example.ChangePoints(noise_std=NAN),
}

# The classes without a numeric parameter: their arguments are data, children or flags.
WITHOUT_PARAMETER = {
    "tensor": {"Add", "Div", "Eye", "Fmod", "Mul", "Permutation", "Sub", "Transform"} | {"Vanilla"},
    "op": {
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
        "Tan",
        "Tanh",
    },
    "sequence": {"Arange", "Constant", "Cumsum", "Sort"},
    "example": {
        "Fields",
        "FlatExampleGenerator",
        "Merge",
        "Transform",
        "DAG",
        "Node",
        "Adding",
    }
    | {"Union", "Vanilla"},
}


@pytest.mark.parametrize("name", CASES)
def test_nan_parameter_raises_at_construction(name: str) -> None:
    with pytest.raises(
        (TypeError, ValueError), match=r"nan|finite|integer|must be an int|weights|greater"
    ):
        CASES[name]()


@pytest.mark.parametrize("module", [op, tensor, sequence, example])
def test_every_generator_is_checked(module: object) -> None:
    package = module.__name__.rsplit(".", maxsplit=1)[-1]
    checked = {name.split(".")[1] for name in CASES if name.startswith(f"{package}.")}
    classes = {name for name in module.__all__ if isinstance(getattr(module, name), type)}
    assert classes == checked | WITHOUT_PARAMETER[package]

r"""Contain the domains of the parameters of the laws."""

from __future__ import annotations

__all__ = ["DOMAINS"]

from startorch.utils.domain import (
    NON_NEGATIVE_INTEGER,
    POSITIVE,
    POSITIVE_PROBABILITY,
    PROBABILITY,
    REAL,
    Domain,
)

# The domain of each parameter of each law. The functions check the sampled
# values with it, and the generators check the constant values.
DOMAINS: dict[str, dict[str, Domain]] = {
    "asinh_uniform": {"low": REAL, "high": REAL},
    "bernoulli": {"prob": PROBABILITY},
    "beta": {"alpha": POSITIVE, "beta": POSITIVE},
    "binomial": {"num_trials": NON_NEGATIVE_INTEGER, "prob": PROBABILITY},
    "cauchy": {"loc": REAL, "scale": POSITIVE},
    "dirichlet": {"concentration": POSITIVE},
    "exponential": {"rate": POSITIVE},
    "gamma": {"concentration": POSITIVE, "rate": POSITIVE},
    "half_cauchy": {"scale": POSITIVE},
    "half_normal": {"std": POSITIVE},
    "laplace": {"loc": REAL, "scale": POSITIVE},
    "log_normal": {"mean": REAL, "std": POSITIVE},
    "log_uniform": {"low": POSITIVE, "high": REAL},
    "multivariate_normal": {"mean": REAL, "covariance": REAL},
    "negative_binomial": {"num_successes": POSITIVE, "prob": POSITIVE_PROBABILITY},
    "normal": {"mean": REAL, "std": POSITIVE},
    "pareto": {"concentration": POSITIVE, "scale": POSITIVE},
    "poisson": {"rate": POSITIVE},
    "student_t": {"df": POSITIVE, "loc": REAL, "scale": POSITIVE},
    "uniform": {"low": REAL, "high": REAL},
    "weibull": {"concentration": POSITIVE, "scale": POSITIVE},
}

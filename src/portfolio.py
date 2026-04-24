from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def estimate_covariance(returns: pd.DataFrame, shrinkage: float = 0.25) -> pd.DataFrame:
    sample = returns.cov()
    variances = np.diag(np.diag(sample.values))
    shrunk = (1.0 - shrinkage) * sample.values + shrinkage * variances
    return pd.DataFrame(shrunk, index=sample.index, columns=sample.columns)


def risk_adjusted_weights(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    weight_cap: float = 0.08,
    ridge: float = 1e-6,
) -> pd.Series:
    expected_returns = expected_returns.dropna()
    assets = expected_returns.index
    covariance = covariance.loc[assets, assets].fillna(0.0)
    if len(assets) == 0:
        return pd.Series(dtype=float)
    if len(assets) == 1:
        return pd.Series([1.0], index=assets)

    mu = expected_returns.values
    cov = covariance.values + np.eye(len(assets)) * ridge
    x0 = np.repeat(1.0 / len(assets), len(assets))
    bounds = [(0.0, weight_cap) for _ in assets]
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def objective(weights: np.ndarray) -> float:
        port_ret = float(weights @ mu)
        port_var = float(weights @ cov @ weights)
        penalty = 1e-3 * float(np.sum(weights**2))
        return -(port_ret / np.sqrt(max(port_var, 1e-12))) + penalty

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        result = minimize(objective, x0=x0, method="SLSQP", bounds=bounds, constraints=constraints)
    if not result.success:
        return pd.Series(x0, index=assets)
    weights = np.clip(result.x, 0.0, weight_cap)
    weights = weights / weights.sum()
    return pd.Series(weights, index=assets)


def equal_weight_weights(assets: pd.Index) -> pd.Series:
    if len(assets) == 0:
        return pd.Series(dtype=float)
    weights = np.repeat(1.0 / len(assets), len(assets))
    return pd.Series(weights, index=assets)


def inverse_vol_weights(returns: pd.DataFrame) -> pd.Series:
    vol = returns.std(ddof=0).replace(0.0, np.nan)
    inv = 1.0 / vol
    inv = inv.replace([np.inf, -np.inf], np.nan).dropna()
    if inv.empty:
        return pd.Series(dtype=float)
    weights = inv / inv.sum()
    return weights

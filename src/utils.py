from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def ensure_dirs(paths: list[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def coerce_numeric(value: Any) -> float:
    if value is None:
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, str):
        value = value.strip()
        if not value or value.startswith("#N/A"):
            return np.nan
        try:
            return float(value)
        except ValueError:
            return np.nan
    return np.nan


def winsorize_row(row: pd.Series, lower: float = 0.025, upper: float = 0.975) -> pd.Series:
    valid = row.dropna()
    if valid.empty:
        return row
    lo = valid.quantile(lower)
    hi = valid.quantile(upper)
    return row.clip(lower=lo, upper=hi)


def zscore_row(row: pd.Series) -> pd.Series:
    valid = row.dropna()
    if len(valid) < 2:
        return row * np.nan
    std = valid.std(ddof=0)
    if std == 0 or np.isnan(std):
        return row * np.nan
    return (row - valid.mean()) / std


def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    returns = returns.dropna()
    if returns.empty:
        return np.nan
    total = float((1.0 + returns).prod())
    years = len(returns) / periods_per_year
    if years <= 0 or total <= 0:
        return np.nan
    return total ** (1.0 / years) - 1.0


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    returns = returns.dropna()
    if len(returns) < 2:
        return np.nan
    return returns.std(ddof=0) * np.sqrt(periods_per_year)


def sharpe_ratio(returns: pd.Series, risk_free: pd.Series | None = None, periods_per_year: int = 252) -> float:
    returns = returns.dropna()
    if returns.empty:
        return np.nan
    if risk_free is None:
        excess = returns
    else:
        aligned = pd.concat([returns, risk_free], axis=1, join="inner").dropna()
        if aligned.empty:
            return np.nan
        excess = aligned.iloc[:, 0] - aligned.iloc[:, 1]
    vol = annualized_volatility(excess, periods_per_year=periods_per_year)
    if vol == 0 or np.isnan(vol):
        return np.nan
    return annualized_return(excess, periods_per_year=periods_per_year) / vol


def sortino_ratio(returns: pd.Series, risk_free: pd.Series | None = None, periods_per_year: int = 252) -> float:
    returns = returns.dropna()
    if returns.empty:
        return np.nan
    if risk_free is None:
        excess = returns
    else:
        aligned = pd.concat([returns, risk_free], axis=1, join="inner").dropna()
        if aligned.empty:
            return np.nan
        excess = aligned.iloc[:, 0] - aligned.iloc[:, 1]
    downside = excess[excess < 0]
    if downside.empty:
        return np.nan
    downside_deviation = float(np.sqrt((downside.pow(2).mean()) * periods_per_year))
    if downside_deviation == 0 or np.isnan(downside_deviation):
        return np.nan
    return annualized_return(excess, periods_per_year=periods_per_year) / downside_deviation


def max_drawdown(returns: pd.Series) -> float:
    returns = returns.dropna()
    if returns.empty:
        return np.nan
    wealth = (1.0 + returns).cumprod()
    peak = wealth.cummax()
    drawdown = wealth / peak - 1.0
    return float(drawdown.min())


def turnover_from_weights(weights: pd.DataFrame) -> pd.Series:
    weights = weights.fillna(0.0)
    return weights.diff().abs().sum(axis=1).fillna(0.0)


def dump_json(data: Any, path: Path) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

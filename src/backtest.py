from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .alpha_model import CrossSectionalAlphaModel, predict_expected_returns
from .factors import combine_factors, resample_rebalance_dates, select_universe
from .portfolio import equal_weight_weights, estimate_covariance, inverse_vol_weights, risk_adjusted_weights
from .utils import (
    annualized_return,
    annualized_volatility,
    max_drawdown,
    sortino_ratio,
    turnover_from_weights,
)


@dataclass
class StrategyConfig:
    name: str
    factor_weights: dict[str, float]
    top_n: int
    rebalance_freq: str = "M"
    weighting: str = "mvo"
    market_cap_limit: int = 250
    min_price: float = 5.0
    cost_bps: float = 10.0
    weight_cap: float = 0.08
    cov_lookback: int = 252
    ret_lookback: int = 126


@dataclass
class BacktestResult:
    config: StrategyConfig
    daily_returns: pd.Series
    benchmark_returns: pd.Series
    risk_free_returns: pd.Series
    weights: pd.DataFrame
    metrics: dict[str, float]


def _make_weight_vector(all_assets: pd.Index, active_weights: pd.Series) -> pd.Series:
    full = pd.Series(0.0, index=all_assets)
    full.loc[active_weights.index] = active_weights
    return full


def _select_expected_returns(
    config: StrategyConfig,
    factor_library: dict[str, pd.DataFrame],
    rebalance_date: pd.Timestamp,
    universe: pd.Index,
    alpha_model: CrossSectionalAlphaModel | None,
) -> pd.Series:
    if alpha_model is not None:
        # Use model-implied returns when the alpha model is available.
        return predict_expected_returns(alpha_model, factor_library, rebalance_date, universe).sort_values(ascending=False)

    # Fall back to the composite factor signal in simpler runs.
    signal = combine_factors(factor_library, config.factor_weights)
    return signal.loc[rebalance_date, universe].dropna().sort_values(ascending=False)


def _build_weights(
    config: StrategyConfig,
    selected: pd.Index,
    expected_returns: pd.Series,
    trailing_returns: pd.DataFrame,
    asset_returns: pd.DataFrame,
    rebalance_date: pd.Timestamp,
) -> pd.Series:
    if config.weighting == "equal":
        return equal_weight_weights(selected)

    if config.weighting == "inv_vol":
        weights = inverse_vol_weights(trailing_returns)
        return weights if not weights.empty else equal_weight_weights(selected)

    cov_window = asset_returns.loc[:rebalance_date, selected].tail(config.cov_lookback).dropna(how="all")
    covariance = estimate_covariance(cov_window.fillna(0.0))
    return risk_adjusted_weights(
        expected_returns,
        covariance,
        weight_cap=config.weight_cap,
    )


def run_strategy(
    config: StrategyConfig,
    fields: dict[str, pd.DataFrame],
    factor_library: dict[str, pd.DataFrame],
    start_date: str,
    end_date: str,
    alpha_model: CrossSectionalAlphaModel | None = None,
) -> BacktestResult:
    prices = fields["PX_LAST"]
    volume = fields["PX_VOLUME"]
    market_cap = fields["CUR_MKT_CAP"]

    benchmark = prices["SPX Index"].pct_change().loc[start_date:end_date].fillna(0.0)
    risk_free = prices["USGG3M Index"].loc[start_date:end_date].ffill() / 100.0 / 252.0

    equities = [col for col in prices.columns if col.endswith("Equity")]
    price_eq = prices[equities]
    volume_eq = volume[equities]
    market_cap_eq = market_cap[equities]

    rebalance_dates = resample_rebalance_dates(price_eq, freq=config.rebalance_freq)
    rebalance_dates = rebalance_dates[(rebalance_dates >= pd.Timestamp(start_date)) & (rebalance_dates <= pd.Timestamp(end_date))]

    asset_returns = price_eq.pct_change(fill_method=None)
    daily_returns = pd.Series(index=price_eq.loc[start_date:end_date].index, dtype=float)
    weight_rows: list[tuple[pd.Timestamp, pd.Series]] = []
    prev_weights = pd.Series(0.0, index=price_eq.columns)

    for idx, rebalance_date in enumerate(rebalance_dates):
        universe = select_universe(
            price_eq,
            market_cap_eq,
            volume_eq,
            rebalance_date,
            min_price=config.min_price,
            top_by_market_cap=config.market_cap_limit,
        )
        if universe.empty:
            continue

        expected_all = _select_expected_returns(config, factor_library, rebalance_date, universe, alpha_model)
        selected = expected_all.head(config.top_n).index
        if len(selected) == 0:
            continue

        trailing_returns = asset_returns.loc[:rebalance_date, selected].tail(config.ret_lookback)
        trailing_returns = trailing_returns.dropna(axis=1, thresh=max(60, int(config.ret_lookback * 0.7)))
        if trailing_returns.empty:
            continue

        selected = trailing_returns.columns
        if alpha_model is None:
            expected_returns = expected_all.loc[selected].rank(pct=True)
        else:
            expected_returns = expected_all.loc[selected]

        active_weights = _build_weights(
            config,
            selected,
            expected_returns,
            trailing_returns,
            asset_returns,
            rebalance_date,
        )

        current_weights = _make_weight_vector(price_eq.columns, active_weights)
        weight_rows.append((rebalance_date, current_weights))

        next_date = rebalance_dates[idx + 1] if idx + 1 < len(rebalance_dates) else price_eq.loc[start_date:end_date].index[-1]
        period_index = daily_returns.loc[rebalance_date:next_date].index
        if len(period_index) == 0:
            prev_weights = current_weights
            continue

        turnover = float((current_weights - prev_weights).abs().sum())
        costs = turnover * (config.cost_bps / 10000.0)

        period_returns = asset_returns.loc[period_index, price_eq.columns].fillna(0.0).mul(current_weights, axis=1).sum(axis=1)
        period_returns.iloc[0] -= costs
        daily_returns.loc[period_index] = period_returns.values
        prev_weights = current_weights

    daily_returns = daily_returns.fillna(0.0)
    weights = pd.DataFrame({dt: w for dt, w in weight_rows}).T if weight_rows else pd.DataFrame(columns=price_eq.columns)
    turnover = turnover_from_weights(weights).mean() if not weights.empty else np.nan

    metrics = {
        "total_return": float((1.0 + daily_returns).prod() - 1.0),
        "annualized_return": annualized_return(daily_returns),
        "annualized_volatility": annualized_volatility(daily_returns),
        "sortino_ratio": sortino_ratio(daily_returns, risk_free),
        "max_drawdown": max_drawdown(daily_returns),
        "avg_turnover": float(turnover) if turnover == turnover else np.nan,
        "benchmark_total_return": float((1.0 + benchmark).prod() - 1.0),
        "benchmark_annualized_return": annualized_return(benchmark),
        "benchmark_sortino_ratio": sortino_ratio(benchmark, risk_free),
        "benchmark_max_drawdown": max_drawdown(benchmark),
        "excess_total_return": float((1.0 + daily_returns).prod() - (1.0 + benchmark).prod()),
    }

    return BacktestResult(
        config=config,
        daily_returns=daily_returns,
        benchmark_returns=benchmark,
        risk_free_returns=risk_free,
        weights=weights,
        metrics=metrics,
    )


def evaluate_configs(
    configs: list[StrategyConfig],
    fields: dict[str, pd.DataFrame],
    factor_library: dict[str, pd.DataFrame],
    start_date: str,
    end_date: str,
    alpha_models: dict[str, CrossSectionalAlphaModel] | None = None,
) -> list[BacktestResult]:
    results = []
    for config in configs:
        model = alpha_models.get(config.name) if alpha_models is not None else None
        results.append(
            run_strategy(
                config,
                fields,
                factor_library,
                start_date=start_date,
                end_date=end_date,
                alpha_model=model,
            )
        )
    return results

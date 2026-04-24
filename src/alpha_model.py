from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .factors import resample_rebalance_dates, select_universe

if TYPE_CHECKING:
    from .backtest import StrategyConfig


@dataclass
class CrossSectionalAlphaModel:
    factor_names: list[str]
    coefficients: pd.Series
    intercept: float
    train_start: str
    train_end: str
    num_periods: int
    avg_r_squared: float


def _fit_single_period(sample: pd.DataFrame, factor_names: list[str]) -> tuple[float, pd.Series, float]:
    x = sample[factor_names].to_numpy(dtype=float)
    y = sample["forward_return"].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(sample)), x])
    solution, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ solution
    residual = y - fitted
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    intercept = float(solution[0])
    coefficients = pd.Series(solution[1:], index=factor_names, dtype=float)
    return intercept, coefficients, r_squared


def fit_cross_sectional_alpha_model(
    config: StrategyConfig,
    fields: dict[str, pd.DataFrame],
    factor_library: dict[str, pd.DataFrame],
    train_start: str,
    train_end: str,
) -> CrossSectionalAlphaModel:
    prices = fields["PX_LAST"]
    volume = fields["PX_VOLUME"]
    market_cap = fields["CUR_MKT_CAP"]

    equities = [col for col in prices.columns if col.endswith("Equity")]
    price_eq = prices[equities]
    volume_eq = volume[equities]
    market_cap_eq = market_cap[equities]

    factor_names = [name for name, weight in config.factor_weights.items() if weight != 0]
    rebalance_dates = resample_rebalance_dates(price_eq, freq=config.rebalance_freq)
    train_start_ts = pd.Timestamp(train_start)
    train_end_ts = pd.Timestamp(train_end)

    coefficient_rows: list[pd.Series] = []
    intercepts: list[float] = []
    r_squared_values: list[float] = []

    for idx, rebalance_date in enumerate(rebalance_dates[:-1]):
        next_date = rebalance_dates[idx + 1]
        if rebalance_date < train_start_ts or next_date > train_end_ts:
            continue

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

        factor_frame = pd.DataFrame(
            {
                factor_name: factor_library[factor_name].loc[rebalance_date, universe]
                for factor_name in factor_names
            }
        )
        forward_returns = price_eq.loc[next_date, universe] / price_eq.loc[rebalance_date, universe] - 1.0
        sample = factor_frame.copy()
        sample["forward_return"] = forward_returns
        sample = sample.replace([np.inf, -np.inf], np.nan).dropna()
        if len(sample) < max(20, len(factor_names) * 8):
            continue

        intercept, coefficients, r_squared = _fit_single_period(sample, factor_names)
        coefficient_rows.append(coefficients)
        intercepts.append(intercept)
        r_squared_values.append(r_squared)

    if coefficient_rows:
        coefficients = pd.DataFrame(coefficient_rows).mean()
        intercept = float(np.nanmean(intercepts))
        avg_r_squared = float(np.nanmean(r_squared_values))
    else:
        # Fallback to the factor weights if the training sample is too sparse.
        coefficients = pd.Series(config.factor_weights, dtype=float)
        intercept = 0.0
        avg_r_squared = np.nan

    return CrossSectionalAlphaModel(
        factor_names=factor_names,
        coefficients=coefficients,
        intercept=intercept,
        train_start=train_start,
        train_end=train_end,
        num_periods=len(coefficient_rows),
        avg_r_squared=avg_r_squared,
    )


def predict_expected_returns(
    model: CrossSectionalAlphaModel,
    factor_library: dict[str, pd.DataFrame],
    date: pd.Timestamp,
    assets: pd.Index,
) -> pd.Series:
    exposures = pd.DataFrame(
        {
            factor_name: factor_library[factor_name].loc[date, assets]
            for factor_name in model.factor_names
        }
    )
    exposures = exposures.replace([np.inf, -np.inf], np.nan).dropna()
    if exposures.empty:
        return pd.Series(dtype=float)
    return model.intercept + exposures.mul(model.coefficients, axis=1).sum(axis=1)

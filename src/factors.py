from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import winsorize_row, zscore_row

CATEGORY_WEIGHTS: dict[str, dict[str, float]] = {
    "momentum": {"mom_12_1": 0.5, "mom_6_1": 0.5},
    "value": {"value_bm": 0.3, "value_ey": 0.7},
    "quality": {"quality_cf": 0.3, "quality_low_debt": 0.7},
}


def cross_sectional_standardize(frame: pd.DataFrame) -> pd.DataFrame:
    clipped = frame.apply(winsorize_row, axis=1)
    return clipped.apply(zscore_row, axis=1)


def compute_momentum(prices: pd.DataFrame, long_window: int = 252, skip_window: int = 21) -> pd.DataFrame:
    return prices.shift(skip_window) / prices.shift(long_window) - 1.0


def compute_short_momentum(prices: pd.DataFrame, lookback: int = 126, skip_window: int = 21) -> pd.DataFrame:
    return prices.shift(skip_window) / prices.shift(lookback) - 1.0


def compute_value(book_value_per_share: pd.DataFrame, prices: pd.DataFrame, lag: int = 45) -> pd.DataFrame:
    return book_value_per_share.shift(lag) / prices


def compute_earnings_yield(earn_yld: pd.DataFrame, lag: int = 5) -> pd.DataFrame:
    return earn_yld.shift(lag)


def compute_cashflow_yield(cashflow: pd.DataFrame, market_cap: pd.DataFrame, lag: int = 45) -> pd.DataFrame:
    return cashflow.shift(lag) / market_cap


def compute_low_leverage(debt_ratio: pd.DataFrame, lag: int = 45) -> pd.DataFrame:
    return -debt_ratio.shift(lag)


def build_category_factors(factors: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {
        category_name: combine_factors(factors, weights)
        for category_name, weights in CATEGORY_WEIGHTS.items()
    }


def build_factor_library(fields: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    prices = fields["PX_LAST"]
    factor_raw = {
        "mom_12_1": compute_momentum(prices, long_window=252, skip_window=21),
        "mom_6_1": compute_short_momentum(prices, lookback=126, skip_window=21),
        "value_bm": compute_value(fields["BOOK_VAL_PER_SH"], prices),
        "value_ey": compute_earnings_yield(fields["EARN_YLD"], lag=5),
        "quality_cf": compute_cashflow_yield(fields["CF_CASH_FROM_OPER"], fields["CUR_MKT_CAP"]),
        "quality_low_debt": compute_low_leverage(fields["TOT_DEBT_TO_TOT_ASSET"]),
    }
    factor_z = {name: cross_sectional_standardize(frame) for name, frame in factor_raw.items()}
    factor_z.update(build_category_factors(factor_z))
    return factor_z


def combine_factors(factors: dict[str, pd.DataFrame], weights: dict[str, float]) -> pd.DataFrame:
    used = []
    for name, weight in weights.items():
        if weight == 0:
            continue
        used.append(factors[name] * weight)
    if not used:
        raise ValueError("No active factors were provided.")
    combined = sum(used)
    return cross_sectional_standardize(combined)


def select_universe(
    prices: pd.DataFrame,
    market_cap: pd.DataFrame,
    volume: pd.DataFrame,
    date: pd.Timestamp,
    min_price: float = 5.0,
    min_history: int = 252,
    top_by_market_cap: int = 250,
) -> pd.Index:
    history = prices.loc[:date]
    if len(history) < min_history:
        return pd.Index([])
    current_price = prices.loc[date]
    current_mcap = market_cap.loc[date]
    current_volume = volume.loc[date]
    valid_history = history.tail(min_history).notna().sum(axis=0) >= int(min_history * 0.9)
    liquid = current_price.ge(min_price) & current_volume.notna() & current_mcap.notna()
    eligible = current_price.index[valid_history & liquid]
    if eligible.empty:
        return eligible
    ranked = current_mcap.loc[eligible].sort_values(ascending=False)
    return ranked.head(top_by_market_cap).index


def resample_rebalance_dates(prices: pd.DataFrame, freq: str = "M") -> pd.DatetimeIndex:
    dates = prices.index.to_series()
    return pd.DatetimeIndex(dates.groupby(dates.dt.to_period(freq)).max().tolist())

from __future__ import annotations

from dataclasses import asdict

import pandas as pd

from src.alpha_model import CrossSectionalAlphaModel, fit_cross_sectional_alpha_model
from src.backtest import BacktestResult, StrategyConfig, evaluate_configs
from src.data_loader import build_or_load_dataset
from src.factors import build_factor_library
from src.reporting import (
    save_metrics_table,
    save_sortino_ratio_chart,
    save_strategy_comparison_chart,
    save_strategy_rank_chart,
)
from src.settings import FIGURE_DIR, REQUIRED_DIRS, TABLE_DIR
from src.utils import ensure_dirs


TRAIN_START = "2015-01-01"
TRAIN_END = "2022-12-31"
TEST_START = "2023-01-01"
TEST_END = "2024-12-31"

PRIMARY_STRATEGY_NAME = "Quality + Value"
BENCHMARK_LABEL = "S&P 500"

COMMON_CONFIG = {
    "top_n": 8,
    "rebalance_freq": "M",
    "weighting": "mvo",
    "market_cap_limit": 200,
    "min_price": 5.0,
    "cost_bps": 10.0,
    "weight_cap": 0.15,
    "cov_lookback": 252,
    "ret_lookback": 126,
}

STRATEGY_DEFINITIONS: list[tuple[str, dict[str, float]]] = [
    # Test single- and multi-factor mixes.
    ("Momentum", {"momentum": 1.0}),
    ("Value", {"value": 1.0}),
    ("Quality", {"quality": 1.0}),
    ("Quality + Value", {"quality": 1.0, "value": 1.0}),
    ("Momentum + Quality", {"momentum": 1.0, "quality": 1.0}),
    ("Momentum + Value", {"momentum": 1.0, "value": 1.0}),
    ("Momentum + Value + Quality", {"momentum": 1.0, "value": 1.0, "quality": 1.0}),
]


def build_strategy_grid() -> list[StrategyConfig]:
    return [
        StrategyConfig(
            name=name,
            factor_weights=factor_weights,
            **COMMON_CONFIG,
        )
        for name, factor_weights in STRATEGY_DEFINITIONS
    ]


def summarize_result(result: BacktestResult) -> dict[str, object]:
    row = {"name": result.config.name}
    row.update(asdict(result.config))
    row.update(result.metrics)
    return row


def summarize_model(config: StrategyConfig, model: CrossSectionalAlphaModel) -> dict[str, object]:
    row: dict[str, object] = {
        "name": config.name,
        "train_start": model.train_start,
        "train_end": model.train_end,
        "num_periods": model.num_periods,
        "avg_r_squared": model.avg_r_squared,
        "intercept": model.intercept,
    }
    for factor_name in model.factor_names:
        row[f"coef_{factor_name}"] = float(model.coefficients.get(factor_name, 0.0))
    return row


def fit_models(
    configs: list[StrategyConfig],
    fields: dict[str, pd.DataFrame],
    factor_library: dict[str, pd.DataFrame],
) -> dict[str, CrossSectionalAlphaModel]:
    return {
        config.name: fit_cross_sectional_alpha_model(
            config,
            fields,
            factor_library,
            train_start=TRAIN_START,
            train_end=TRAIN_END,
        )
        for config in configs
    }


def run_test_window(
    configs: list[StrategyConfig],
    fields: dict[str, pd.DataFrame],
    factor_library: dict[str, pd.DataFrame],
) -> tuple[dict[str, CrossSectionalAlphaModel], list[BacktestResult], pd.DataFrame]:
    models = fit_models(configs, fields, factor_library)
    results = evaluate_configs(
        configs,
        fields,
        factor_library,
        start_date=TEST_START,
        end_date=TEST_END,
        alpha_models=models,
    )
    table = pd.DataFrame([summarize_result(result) for result in results]).sort_values(
        "excess_total_return",
        ascending=False,
    )
    return models, results, table


def save_alpha_model_table(
    configs: list[StrategyConfig],
    models: dict[str, CrossSectionalAlphaModel],
) -> None:
    rows = [summarize_model(config, models[config.name]) for config in configs]
    pd.DataFrame(rows).to_csv(TABLE_DIR / "alpha_model_summary.csv", index=False, encoding="utf-8-sig")


def get_result(results: list[BacktestResult], strategy_name: str) -> BacktestResult:
    for result in results:
        if result.config.name == strategy_name:
            return result
    raise KeyError(f"Strategy {strategy_name} was not found in the results.")


def build_run_summary(
    primary_test_result: BacktestResult,
    test_model: CrossSectionalAlphaModel,
    metrics_table: pd.DataFrame,
) -> dict[str, object]:
    ranking = metrics_table[["name", "total_return", "excess_total_return", "sortino_ratio", "max_drawdown"]].to_dict(
        orient="records"
    )
    return {
        "best_strategy": primary_test_result.config.name,
        "train_window": {
            "start": TRAIN_START,
            "end": TRAIN_END,
        },
        "test_window": {
            "start": TEST_START,
            "end": TEST_END,
        },
        "primary_model": summarize_model(primary_test_result.config, test_model),
        "primary_test_metrics": primary_test_result.metrics,
        "strategy_ranking": ranking,
    }


def save_comparison_figures(
    test_results: list[BacktestResult],
    test_table: pd.DataFrame,
) -> None:
    # Split plots by factor count.
    single_factor_returns = {
        result.config.name: result.daily_returns
        for result in test_results
        if len(result.config.factor_weights) == 1
    }
    multi_factor_returns = {
        result.config.name: result.daily_returns
        for result in test_results
        if len(result.config.factor_weights) > 1
    }
    benchmark_returns = test_results[0].benchmark_returns

    save_strategy_comparison_chart(
        single_factor_returns,
        benchmark_returns,
        FIGURE_DIR / "single_factor_strategies_vs_sp500.png",
        "Single-Factor Alpha + MVO Strategies vs S&P 500 (2023-2024)",
        benchmark_label=BENCHMARK_LABEL,
    )
    save_strategy_comparison_chart(
        multi_factor_returns,
        benchmark_returns,
        FIGURE_DIR / "multi_factor_strategies_vs_sp500.png",
        "Multi-Factor Alpha + MVO Strategies vs S&P 500 (2023-2024)",
        benchmark_label=BENCHMARK_LABEL,
    )
    save_strategy_rank_chart(
        test_table,
        FIGURE_DIR / "strategy_excess_return_ranking.png",
        "Alpha + MVO Strategy Excess Return Ranking (2023-2024)",
        value_col="excess_total_return",
    )
    sortino_table = pd.concat(
        [
            test_table[["name", "sortino_ratio"]],
            pd.DataFrame([{"name": BENCHMARK_LABEL, "sortino_ratio": float(test_results[0].metrics["benchmark_sortino_ratio"])}]),
        ],
        ignore_index=True,
    )
    save_sortino_ratio_chart(
        sortino_table,
        FIGURE_DIR / "sortino_ratio_comparison.png",
        "Sortino Ratio Comparison: Alpha + MVO Strategies vs S&P 500",
    )


def main() -> None:
    print("Starting run...")
    ensure_dirs(REQUIRED_DIRS)

    print("Loading data...")
    dataset = build_or_load_dataset()

    print("Building factors...")
    factor_library = build_factor_library(dataset.fields)
    configs = build_strategy_grid()

    print("Running train/test evaluation...")
    test_models, test_results, test_table = run_test_window(
        configs,
        dataset.fields,
        factor_library,
    )

    print("Saving tables and charts...")
    save_metrics_table(test_table, TABLE_DIR / "strategy_metrics.csv")
    save_alpha_model_table(configs, test_models)

    save_comparison_figures(test_results, test_table)
    print("Run finished.")


if __name__ == "__main__":
    main()

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from .settings import DATA_DIR, RAW_DATA_FILE
from .utils import coerce_numeric


TARGET_FIELDS = [
    "PX_LAST",
    "PX_VOLUME",
    "CUR_MKT_CAP",
    "BOOK_VAL_PER_SH",
    "EARN_YLD",
    "CF_CASH_FROM_OPER",
    "TOT_DEBT_TO_TOT_ASSET",
    "NET_INCOME",
    "SALES_REV_TURN",
]

SPECIAL_TICKERS = {"SPX Index", "USGG3M Index"}
FIELD_CACHE_TEMPLATE = "field_{field}.parquet"
META_CACHE_FILE = DATA_DIR / "metadata.parquet"


@dataclass
class DatasetBundle:
    fields: dict[str, pd.DataFrame]
    metadata: pd.DataFrame


def _normalize_ticker(raw: str) -> str:
    return " ".join(str(raw).split()).strip()


def _extract_security_starts(header_row: Iterable[object]) -> list[tuple[int, str]]:
    starts: list[tuple[int, str]] = []
    seen: set[str] = set()
    for idx, value in enumerate(header_row):
        if value is None:
            continue
        ticker = _normalize_ticker(value)
        if ticker in seen:
            continue
        seen.add(ticker)
        starts.append((idx, ticker))
    return starts


def _default_security_filter(ticker: str) -> bool:
    if ticker in SPECIAL_TICKERS:
        return True
    return ticker.endswith("Equity")


def build_or_load_dataset(force: bool = False) -> DatasetBundle:
    if not force and META_CACHE_FILE.exists():
        metadata = pd.read_parquet(META_CACHE_FILE)
        fields = {}
        for field in TARGET_FIELDS:
            path = DATA_DIR / FIELD_CACHE_TEMPLATE.format(field=field)
            if path.exists():
                fields[field] = pd.read_parquet(path)
        if len(fields) == len(TARGET_FIELDS):
            return DatasetBundle(fields=fields, metadata=metadata)
    return build_dataset_from_excel()


def build_dataset_from_excel() -> DatasetBundle:
    workbook = load_workbook(RAW_DATA_FILE, read_only=True, data_only=True)
    worksheet = workbook.worksheets[1]

    header4 = list(next(worksheet.iter_rows(min_row=4, max_row=4, values_only=True)))
    header6 = list(next(worksheet.iter_rows(min_row=6, max_row=6, values_only=True)))
    starts = [(idx, ticker) for idx, ticker in _extract_security_starts(header4) if _default_security_filter(ticker)]

    selected = []
    for start, ticker in starts:
        field_codes = header6[start : start + 13]
        field_positions = {field: start + offset for offset, field in enumerate(field_codes) if field in TARGET_FIELDS}
        if "PX_LAST" not in field_positions:
            continue
        selected.append((ticker, field_positions))

    dates: list[pd.Timestamp] = []
    matrices = {
        field: np.full((worksheet.max_row - 6, len(selected)), np.nan, dtype=np.float64)
        for field in TARGET_FIELDS
    }

    for row_idx, row in enumerate(worksheet.iter_rows(min_row=7, values_only=True)):
        dt = row[0]
        if dt is None:
            continue
        dates.append(pd.Timestamp(dt))
        for asset_idx, (_, positions) in enumerate(selected):
            for field, col_idx in positions.items():
                matrices[field][row_idx, asset_idx] = coerce_numeric(row[col_idx])

    dates_index = pd.DatetimeIndex(dates, name="date")
    asset_names = [ticker for ticker, _ in selected]

    metadata = pd.DataFrame({"ticker": asset_names})
    metadata["is_equity"] = metadata["ticker"].str.endswith("Equity")
    metadata["is_special"] = metadata["ticker"].isin(list(SPECIAL_TICKERS))
    metadata.to_parquet(META_CACHE_FILE, index=False)

    field_frames: dict[str, pd.DataFrame] = {}
    valid_rows = slice(0, len(dates_index))
    for field, matrix in matrices.items():
        frame = pd.DataFrame(matrix[valid_rows, :], index=dates_index, columns=asset_names)
        field_frames[field] = frame
        frame.to_parquet(DATA_DIR / FIELD_CACHE_TEMPLATE.format(field=field))

    return DatasetBundle(fields=field_frames, metadata=metadata)

"""Loading flight logs for identification and validation (DJI JSON, CSV)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mini2sim.logs.preprocess import preprocess
from mini2sim.logs.schema import ALL_COLUMNS, validate_flight_log


def read_csv_log(path: str | Path) -> pd.DataFrame:
    """Canonical flight log from a CSV with the schema columns (see :func:`write_csv_log`)."""
    df = pd.read_csv(path)
    df = df[[c for c in ALL_COLUMNS if c in df.columns]]
    df["flight_mode"] = df["flight_mode"].astype(str).astype(object)
    df["is_flying"] = df["is_flying"].astype(bool)
    df.attrs.update(source="csv", aircraft="DJI Mini 2", sample_rate=float("nan"))
    return validate_flight_log(df)


def write_csv_log(df: pd.DataFrame, path: str | Path) -> None:
    """Write a canonical log as CSV (``attrs`` are not kept)."""
    df.to_csv(path, index=False)


def load_flight_log(path: str | Path, rate_hz: float = 10.0, trim: bool = True) -> pd.DataFrame:
    """Load ``path`` (DJI ``dji-log`` JSON or schema CSV) as a uniformly sampled canonical log.

    The log is resampled to ``rate_hz`` and trimmed to its airborne part
    (:func:`mini2sim.logs.preprocess.preprocess`) unless it already is on that grid.
    """
    p = Path(path)
    if p.suffix.lower() == ".json":
        from mini2sim.logs.dji import load_dji_json

        df = load_dji_json(p)
    elif p.suffix.lower() == ".csv":
        df = read_csv_log(p)
    else:
        raise ValueError(f"unsupported log format {p.suffix!r} (use .json from dji-log or .csv)")
    t = df["t"].to_numpy(dtype=float)
    uniform = np.ptp(np.diff(t)) < 1e-6 and abs(np.median(np.diff(t)) - 1.0 / rate_hz) < 1e-6
    if not uniform:
        df = preprocess(df, rate_hz, trim=trim)
    elif trim:
        from mini2sim.logs.preprocess import trim_airborne

        df = trim_airborne(df)
    df.attrs["name"] = p.name
    return df

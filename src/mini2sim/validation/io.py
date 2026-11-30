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


# ------------------------------------------------------------------ identification result files
def save_identification(result, base, path: str | Path, vehicle_params=None) -> None:
    """Write an identification result YAML with the mapped vehicle parameters and winds.

    The file is :func:`mini2sim.sysid.save_result` plus the keys ``vehicle_params`` (nested
    parameter mapping, loadable with :func:`load_identification`), ``wind_ned`` (per input log:
    ``[north, east]`` m/s, the constant-wind estimate) and ``mapping`` (what was changed).
    """
    import yaml

    from mini2sim.sysid import save_result, to_vehicle_params
    from mini2sim.vehicle.params import params_to_dict

    p = vehicle_params if vehicle_params is not None else to_vehicle_params(result, base)
    save_result(result, path)
    with open(path, encoding="utf-8") as fh:
        d = yaml.safe_load(fh)
    d["vehicle_params"] = params_to_dict(p)
    d["mapping"] = [
        {k: (float(v) if isinstance(v, int | float) and v is not None else v) for k, v in m.items()}
        for m in p.extra.get("sysid_mapping", [])
    ]
    d["wind_ned"] = (
        {int(g): [float(w[0].value), float(w[1].value)] for g, w in result.drag.wind.items()}
        if result.drag is not None
        else {}
    )
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(d, fh, sort_keys=False, default_flow_style=None, width=100)


def load_identification(path: str | Path):
    """Read a file written by :func:`save_identification`.

    Returns ``(vehicle_params, wind_ned, parameters)``: the :class:`VehicleParams`, the dict
    ``log index -> (north, east)`` and the flat ``name -> {value, std, ...}`` parameter table.
    """
    import yaml

    from mini2sim.vehicle.params import params_from_dict

    with open(path, encoding="utf-8") as fh:
        d = yaml.safe_load(fh)
    if "vehicle_params" not in d:
        raise ValueError(f"{path} has no 'vehicle_params'; produce it with run_identification.py")
    wind = {int(k): (float(v[0]), float(v[1])) for k, v in (d.get("wind_ned") or {}).items()}
    return params_from_dict(d["vehicle_params"]), wind, d.get("parameters", {})

"""Workload analysis & clash detection."""
from __future__ import annotations

import numpy as np
import pandas as pd


def capacity_series(index: pd.DatetimeIndex, weekday_cap: float, weekend_cap: float) -> pd.Series:
    caps = np.where(index.dayofweek >= 5, weekend_cap, weekday_cap)
    return pd.Series(caps, index=index, dtype=float)


def daily_load(df: pd.DataFrame, grid_start: pd.Timestamp, n_days: int,
               start: pd.Timestamp, window: int = 5) -> pd.Series:
    """Expected hours per day if the student works in the last `window` days
    before each deadline (the typical 'last-minute' behaviour that causes clashes)."""
    idx = pd.date_range(grid_start, periods=n_days)
    load = pd.Series(0.0, index=idx)
    for r in df.itertuples():
        if r.deadline < start:
            continue
        span_start = max(start, r.deadline - pd.Timedelta(days=window - 1))
        span = pd.date_range(span_start, r.deadline)
        share = r.effort_hours / len(span)
        for d in span:
            if d in load.index:
                load.loc[d] += share
    return load


def heatmap_matrix(load: pd.Series) -> np.ndarray:
    """7 x weeks matrix (rows Mon..Sun). `load` must start on a Monday and be a multiple of 7 days."""
    weeks = len(load) // 7
    return load.values[: weeks * 7].reshape(weeks, 7).T


def detect_clashes(df: pd.DataFrame, load: pd.Series, caps: pd.Series, window: int = 5) -> list[dict]:
    """Return alert dicts: heavy-workload days and deadline pile-ups."""
    alerts: list[dict] = []

    for day, hours in load.items():
        cap = max(caps.loc[day], 0.5)
        if hours > cap + 1e-9:
            ratio = hours / cap
            due = df[(df["deadline"] >= day) & (df["deadline"] <= day + pd.Timedelta(days=window - 1))]
            names = ", ".join(due["title"].head(4))
            alerts.append({
                "date": day,
                "severity": "High" if ratio >= 1.5 else "Medium",
                "title": f"Heavy workload on {day:%a %d %b}",
                "detail": f"{hours:.1f}h expected vs {cap:.1f}h comfortable limit. Competing: {names}",
            })

    if not df.empty:
        for day, grp in df.groupby("deadline"):
            if len(grp) >= 2:
                alerts.append({
                    "date": day,
                    "severity": "High" if len(grp) >= 3 else "Medium",
                    "title": f"{len(grp)} deadlines on {day:%a %d %b}",
                    "detail": ", ".join(grp["title"]),
                })

    alerts.sort(key=lambda a: (a["date"], a["severity"] != "High"))
    return alerts


def weekly_summary(df: pd.DataFrame, load: pd.Series, caps: pd.Series) -> pd.DataFrame:
    """Per-week hours, peak day, deadlines and status."""
    week_start = load.index - pd.to_timedelta(load.index.dayofweek, unit="D")
    rows = []
    for i, (ws, grp) in enumerate(load.groupby(week_start), start=1):
        cap_grp = caps.loc[grp.index]
        over_days = int((grp > cap_grp + 1e-9).sum())
        n_due = int(((df["deadline"] >= ws) & (df["deadline"] < ws + pd.Timedelta(days=7))).sum()) if not df.empty else 0
        peak_ratio = float((grp / cap_grp.clip(lower=0.5)).max())
        status = "High workload" if peak_ratio >= 1.5 else "Busy" if over_days else "OK"
        rows.append({
            "Week": f"Week {i}",
            "Starts": ws.strftime("%d %b"),
            "Total hours": round(float(grp.sum()), 1),
            "Peak day (h)": round(float(grp.max()), 1),
            "Deadlines": n_due,
            "Status": status,
        })
    return pd.DataFrame(rows)

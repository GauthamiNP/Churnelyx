"""The scored customers and model results the dashboard and API read.

Built by train.py. There is one row per original customer, and each Risk comes from a
model that never saw that customer or any copy of them.
"""
import json
from functools import lru_cache

import pandas as pd

from .business import risk_band
from .data import CATEGORICAL, FEATURES, LABELS, ROOT, TARGET

REPORTS = ROOT / "reports"
SORTS = {
    "risk": ("Risk", False), "risk_low": ("Risk", True),
    "tenure": ("Tenure", True), "id": ("CustomerID", True),
}
BANDS = ["High", "Medium", "Low"]
FEW = 20  # rates from fewer customers than this are flagged, not trusted


@lru_cache
def customers() -> pd.DataFrame:
    path = REPORTS / "customers.csv"
    if not path.exists():
        raise SystemExit("No scored customers. Run: python -m churnelyx.train")
    df = pd.read_csv(path)
    df["Band"] = df["Risk"].map(risk_band)
    df["TenureGroup"] = pd.cut(
        df["Tenure"], [-1, 1, 6, 12, 24, 100], labels=["0-1", "2-6", "7-12", "13-24", "25+"]
    ).astype(object).fillna("Unknown")
    df["Complained"] = df["Complain"].map({0: "No", 1: "Yes"})
    return df


@lru_cache
def metrics() -> dict:
    return json.loads((REPORTS / "metrics.json").read_text())


SEGMENTS = {
    "TenureGroup": ("Months as a customer", ["0-1", "2-6", "7-12", "13-24", "25+", "Unknown"]),
    "Complained": ("Complained last month", ["Yes", "No"]),
    **{c: (LABELS[c], None) for c in CATEGORICAL},
    "CityTier": ("City tier", None),
    "SatisfactionScore": ("Satisfaction score", None),
    "NumberOfDeviceRegistered": ("Devices registered", None),
}


def _order(df, column):
    fixed = SEGMENTS[column][1]
    return fixed if fixed else sorted(df[column].unique())


def segment(column: str) -> list[dict]:
    """Actual churn rate for each value of one column."""
    df = customers()
    rows = df.groupby(column)[TARGET].agg(["size", "mean"])
    return [
        {"label": str(v), "customers": int(rows.loc[v, "size"]), "rate": float(rows.loc[v, "mean"]),
         "few": bool(rows.loc[v, "size"] < FEW)}
        for v in _order(df, column) if v in rows.index
    ]


def cross(row: str, column: str) -> dict:
    """Actual churn rate for every pair of values of two columns."""
    df = customers()
    table = df.groupby([row, column])[TARGET].agg(["size", "mean"])
    columns = _order(df, column)
    body = []
    for r in _order(df, row):
        cells = []
        for c in columns:
            n = int(table["size"].get((r, c), 0))
            cells.append({"customers": n, "few": n < FEW,
                          "rate": float(table["mean"].get((r, c), 0)) if n else None})
        body.append({"label": str(r), "cells": cells})
    return {"columns": [str(c) for c in columns], "rows": body}


def search(q="", band="", complained="", tenure="", category="", sort="risk") -> pd.DataFrame:
    df = customers()
    if q:
        df = df[df["CustomerID"].astype(str).str.contains(q, regex=False)]
    for column, wanted in (("Band", band), ("Complained", complained),
                           ("TenureGroup", tenure), ("PreferedOrderCat", category)):
        if wanted:
            df = df[df[column] == wanted]
    column, ascending = SORTS.get(sort, SORTS["risk"])
    return df.sort_values([column, "CustomerID"], ascending=[ascending, True])


def find(customer_id: int) -> dict | None:
    df = customers()
    match = df[df["CustomerID"] == customer_id]
    return None if match.empty else match.iloc[0].to_dict()


def as_json(row: dict) -> dict:
    """A customer in the API's shape, with blanks as null."""
    details = {}
    for f in FEATURES:
        v = row[f]
        details[f] = None if pd.isna(v) else v if isinstance(v, str) else float(v)
    return {
        "customer_id": int(row["CustomerID"]), "risk": float(row["Risk"]),
        "band": row["Band"], "left": bool(row[TARGET]), "details": details,
    }

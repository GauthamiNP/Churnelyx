"""Load and clean the customer data, and find copies of the same customer."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "ecommerce_churn.xlsx"
TARGET = "Churn"

NUMERIC = [
    "Tenure", "CityTier", "WarehouseToHome", "HourSpendOnApp",
    "NumberOfDeviceRegistered", "SatisfactionScore", "NumberOfAddress",
    "Complain", "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount",
    "DaySinceLastOrder", "CashbackAmount",
]
CATEGORICAL = [
    "PreferredLoginDevice", "PreferredPaymentMode", "Gender",
    "PreferedOrderCat", "MaritalStatus",
]
FEATURES = NUMERIC + CATEGORICAL  # spellings are the dataset's own
PERSONAL = ["Gender", "MaritalStatus"]  # assessed separately, see train.py

LABELS = {
    "Tenure": "Months as a customer",
    "CityTier": "City tier",
    "WarehouseToHome": "Distance from warehouse",
    "HourSpendOnApp": "Hours on the app",
    "NumberOfDeviceRegistered": "Devices registered",
    "SatisfactionScore": "Satisfaction score",
    "NumberOfAddress": "Saved addresses",
    "Complain": "Complained last month",
    "OrderAmountHikeFromlastYear": "Order growth on last year (%)",
    "CouponUsed": "Coupons used last month",
    "OrderCount": "Orders last month",
    "DaySinceLastOrder": "Days since last order",
    "CashbackAmount": "Average cashback",
    "PreferredLoginDevice": "Login device",
    "PreferredPaymentMode": "Payment method",
    "Gender": "Gender",
    "PreferedOrderCat": "Favourite category",
    "MaritalStatus": "Marital status",
}

# The same thing is written in more than one way in the raw file.
SYNONYMS = {
    "PreferredLoginDevice": {"Phone": "Mobile Phone"},
    "PreferredPaymentMode": {"CC": "Credit Card", "COD": "Cash on Delivery"},
    "PreferedOrderCat": {"Mobile": "Mobile Phone"},
}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Merge duplicate category names. Missing values are left for the model pipeline."""
    df = df.copy()
    for column, mapping in SYNONYMS.items():
        df[column] = df[column].replace(mapping)
    return df


def load_raw(path: Path = DATA_FILE) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name="E Comm")


def customer_families(raw: pd.DataFrame) -> np.ndarray:
    """Give every row the id of the original customer profile it was copied from.

    The published file is not 5,630 independent customers. It was enlarged by copying:

    * The second half (row i + 2815) repeats the first half. The label and five other
      columns are identical, and the numeric columns are shifted by a constant
      (tenure + 1, cashback + 25, ...).
    * Within each half, most rows appear twice with a few fields changed. The copy is
      usually 1470 rows further on, and for some rows a different distance away.

    CustomerID differs between copies, so a normal duplicate check misses them. A random
    train/test split then puts copies of one customer on both sides.

    This is a heuristic built from patterns seen in this one file. It is strong evidence,
    not proof that every original customer has been identified.
    """
    n, half, step = len(raw), 2815, 1470
    if n != 2 * half:
        raise ValueError("Copy pattern is only known for the original 5,630-row file")

    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    codes = np.column_stack(
        [pd.factorize(raw[c], use_na_sentinel=False)[0] for c in FEATURES]
    )
    for i in range(half):
        parent[find(i)] = find(i + half)
    # At the usual distance, unrelated rows agree on 9 of 18 fields at most, copies on 13+.
    # At any distance, 15+ is a copy bar one or two coincidences. Linking those by mistake
    # is harmless, while missing a copy would leak.
    first = codes[:half]
    for i in range(half):
        matches = (first[i + 1:] == first[i]).sum(axis=1)
        linked = matches >= 15
        if i + step < half:
            linked[step - 1] |= matches[step - 1] >= 13
        for j in np.flatnonzero(linked):
            parent[find(i)] = find(i + 1 + j)
    return np.array([find(i) for i in range(n)])


def load():
    """Return features, target and family ids."""
    raw = load_raw()
    df = clean(raw)
    return df[FEATURES], df[TARGET], customer_families(raw)

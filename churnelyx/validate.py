"""Check customer details that arrive from the web form or the API."""
import math

from .data import CATEGORICAL, FEATURES, LABELS, SYNONYMS

# name: (lowest, highest) accepted, the range seen in the data
RANGES = {
    "Tenure": (0, 61), "CityTier": (1, 3), "WarehouseToHome": (5, 127),
    "HourSpendOnApp": (0, 5), "NumberOfDeviceRegistered": (1, 6),
    "SatisfactionScore": (1, 5), "NumberOfAddress": (1, 22), "Complain": (0, 1),
    "OrderAmountHikeFromlastYear": (11, 26), "CouponUsed": (0, 16),
    "OrderCount": (1, 16), "DaySinceLastOrder": (0, 46), "CashbackAmount": (0, 325),
}
CHOICES = {
    "PreferredLoginDevice": ["Mobile Phone", "Computer"],
    "PreferredPaymentMode": ["Debit Card", "Credit Card", "E wallet", "UPI", "Cash on Delivery"],
    "Gender": ["Female", "Male"],
    "PreferedOrderCat": ["Laptop & Accessory", "Mobile Phone", "Fashion", "Grocery", "Others"],
    "MaritalStatus": ["Married", "Single", "Divorced"],
}


def number(value, low, high) -> float | None:
    """The value as a float, or None if it is not a number in range."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and low <= value <= high else None


def customer(record, features) -> tuple[dict, dict]:
    """Return (clean values, {field: problem}). Blank numbers mean "unknown"."""
    if not isinstance(record, dict):
        return {}, {"customer": "must be an object of field names and values"}
    # Known fields the model doesn't use, such as Gender, are ignored. Typos are not.
    allowed = {*FEATURES, "CustomerID", "Churn"}
    errors = {str(k): "unknown field" for k in record if k not in allowed}
    values = {}
    for name in features:
        if name not in record:
            errors[name] = "missing"
            continue
        raw = record[name]
        if name in CATEGORICAL:
            raw = SYNONYMS.get(name, {}).get(raw, raw) if isinstance(raw, str) else None
            values[name] = raw
            if raw not in CHOICES[name]:
                errors[name] = "must be one of: " + ", ".join(CHOICES[name])
        elif raw is None or raw == "":
            values[name] = float("nan")
        else:
            low, high = RANGES[name]
            values[name] = number(raw, low, high)
            if values[name] is None:
                errors[name] = f"must be a number from {low} to {high}"
    return values, errors


def label_errors(errors: dict) -> list[str]:
    return [f"{LABELS.get(name, name)}: {problem}." for name, problem in errors.items()]

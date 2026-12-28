"""Score customers.  python -m churnelyx.predict customers.csv scored.csv"""
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import xgboost

from .data import LABELS, ROOT, clean

MODEL_FILE = ROOT / "models" / "churnelyx.joblib"


@lru_cache
def bundle() -> dict:
    """The saved model. It only loads safely with the library versions that made it."""
    if not MODEL_FILE.exists():
        raise SystemExit("No saved model. Run: python -m churnelyx.train")
    saved = joblib.load(MODEL_FILE)
    here = {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}
    if saved["versions"] != here:
        raise SystemExit(
            f"The saved model was made with {saved['versions']}, but this computer has {here}.\n"
            "Run: pip install -r requirements.txt   or retrain: python -m churnelyx.train"
        )
    return saved


def score(customers: pd.DataFrame) -> pd.Series:
    """Churn probability for each row. Blank cells are fine, missing columns are not."""
    features = bundle()["features"]
    missing = [c for c in features if c not in customers]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    p = bundle()["model"].predict_proba(clean(customers)[features])[:, 1]
    return pd.Series(p, customers.index, name="ChurnProbability")


def reasons(customer: dict, top: int = 4) -> list[dict]:
    """What moves this customer's risk most, compared with a typical customer.

    Each answer is swapped for the typical one, and the change in risk is recorded.
    It describes the model, not proven causes.
    """
    typical, features = bundle()["typical"], bundle()["features"]
    swapped = pd.DataFrame([customer] + [{**customer, f: typical[f]} for f in features])
    p = score(swapped)
    effects = [
        {"feature": f, "label": LABELS[f], "effect": float(p[0] - p[i + 1])}
        for i, f in enumerate(features)
    ]
    effects = [e for e in effects if abs(e["effect"]) >= 0.005]
    return sorted(effects, key=lambda e: -abs(e["effect"]))[:top]


def main(argv: list[str]):
    if len(argv) != 2:
        raise SystemExit("Usage: python -m churnelyx.predict customers.csv scored.csv")
    source, target = map(Path, argv)
    df = pd.read_csv(source)
    try:
        df["ChurnProbability"] = score(df).round(4)
    except ValueError as error:
        raise SystemExit(str(error))
    df["Contact"] = df["ChurnProbability"] >= bundle()["threshold"]
    df.sort_values("ChurnProbability", ascending=False).to_csv(target, index=False)
    print(f"Scored {len(df)} customers, {df['Contact'].sum()} worth contacting: {target}")


if __name__ == "__main__":
    main(sys.argv[1:])

"""Train, compare and explain the models:  python -m churnelyx.train"""
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedGroupKFold, StratifiedKFold, cross_val_predict, cross_validate,
)

from . import charts
from .business import Campaign, capture_at, simulate
from .data import CATEGORICAL, FEATURES, LABELS, PERSONAL, ROOT, TARGET, load
from .models import SEED, candidates, tutorial_model

REPORTS, MODEL_FILE = ROOT / "reports", ROOT / "models" / "churnelyx.joblib"
IMPERSONAL = [f for f in FEATURES if f not in PERSONAL]
FEATURE_SETS = {"with_personal": FEATURES, "without_personal": IMPERSONAL}
DEPLOYED = "without_personal"  # see "Gender and marital status" in the README


def grouped_folds():
    return StratifiedGroupKFold(5, shuffle=True, random_state=SEED)


def scores(y, p, threshold=0.5) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    guess = p >= threshold
    return {
        "roc_auc": roc_auc_score(y, p),
        "avg_precision": average_precision_score(y, p),
        "f1": f1_score(y, guess),
        "precision": precision_score(y, guess, zero_division=0),
        "recall": recall_score(y, guess),
        "accuracy": float((guess == y).mean()),
        "brier": brier_score_loss(y, p),
    }


def by_family(y, p, family) -> tuple[np.ndarray, np.ndarray]:
    """One row per original customer: the average risk over its copies, and its label."""
    grouped = pd.DataFrame({"y": np.asarray(y), "p": p}).groupby(np.asarray(family)).mean()
    return (grouped["y"] >= 0.5).astype(int).to_numpy(), grouped["p"].to_numpy()


def both_levels(y, p, family) -> dict:
    return {"family": scores(*by_family(y, p, family)), "record": scores(y, p)}


def compare_splits(model, X, y, family) -> dict:
    """Cross-validate one model on the same rows with two ways of splitting them.

    The gap between the two is the leak caused by copied customers.
    """
    metrics = ["f1", "roc_auc", "accuracy"]
    out = {}
    for prefix, cv, groups in (
        ("cv", grouped_folds(), family),
        ("leaky", StratifiedKFold(5, shuffle=True, random_state=SEED), None),
    ):
        result = cross_validate(model, X, y, groups=groups, cv=cv, scoring=metrics, n_jobs=-1)
        out.update({f"{prefix}_{m}": result[f"test_{m}"].mean() for m in metrics})
    return out


def tune(features, Xtr, ytr, ftr, Xte, yte, fte) -> tuple[dict, dict]:
    """Tune every candidate on the training customers, then score it once on the test set."""
    table, fitted = {}, {}
    for name, (pipeline, grid) in candidates(features).items():
        search = GridSearchCV(
            pipeline, grid, scoring="average_precision", cv=grouped_folds(), n_jobs=-1
        ).fit(Xtr[features], ytr, groups=ftr)
        best = fitted[name] = search.best_estimator_
        unseen = cross_val_predict(best, Xtr[features], ytr, groups=ftr, cv=grouped_folds(),
                                   method="predict_proba", n_jobs=-1)[:, 1]
        table[name] = {
            "params": search.best_params_,
            "cv": both_levels(ytr, unseen, ftr),
            "test": both_levels(yte, best.predict_proba(Xte[features])[:, 1], fte),
        }
        print(f"{name:20s} average precision per customer: "
              f"CV {table[name]['cv']['family']['avg_precision']:.3f}, "
              f"test {table[name]['test']['family']['avg_precision']:.3f}")
    return table, fitted


def best_of(table) -> str:
    """Chosen on cross-validation, never on the test set."""
    return max(table, key=lambda n: table[n]["cv"]["family"]["avg_precision"])


def bootstrap_gap(y, a, b, rounds=1000) -> list[float]:
    """95% interval for average precision of `a` minus `b`, resampling customers."""
    rng = np.random.default_rng(SEED)
    gaps = []
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))
        gaps.append(average_precision_score(y[i], a[i]) - average_precision_score(y[i], b[i]))
    return np.percentile(gaps, [2.5, 97.5]).tolist()


def group_rates(profiles, risk, threshold) -> list[dict]:
    """How the contact rule treats each gender and marital status."""
    contacted, rows = risk >= threshold, []
    for column in PERSONAL:
        for value, index in profiles.groupby(column).indices.items():
            left = profiles[TARGET].to_numpy()[index] == 1
            rows.append({
                "group": LABELS[column], "value": value, "customers": len(index),
                "churn_rate": float(left.mean()),
                "contacted": float(contacted[index].mean()),
                "leavers_found": float(contacted[index][left].mean()),
                "false_alarms": float(contacted[index][~left].mean()),
            })
    return rows


def main():
    X, y, family = load()
    # Hold out a fifth of the customer families. No copy of a test customer is in training.
    train, test = next(grouped_folds().split(X, y, family))
    parts = (X.iloc[train], y.iloc[train], family[train],
             X.iloc[test], y.iloc[test], family[test])
    Xtr, ytr, ftr, Xte, yte, fte = parts

    # The first row of each family stands for that customer in every business figure.
    first = pd.Series(range(len(X))).groupby(family).first().sort_values().to_numpy()
    profiles = pd.concat([X, y], axis=1).iloc[first].reset_index(drop=True)
    campaign = Campaign()

    results, fitted, risks = {}, {}, {}
    for key, features in FEATURE_SETS.items():
        print(key)
        table, models = tune(features, *parts)
        winner = best_of(table)
        fitted[key] = models
        # Every customer scored by a model that saw none of its copies.
        unseen = cross_val_predict(models[winner], X[features], y, groups=family,
                                   cv=grouped_folds(), method="predict_proba", n_jobs=-1)
        risks[key] = unseen[first, 1]
        results[key] = {
            "winner": winner, "models": table,
            "profiles": scores(profiles[TARGET], risks[key]),
            "groups": group_rates(profiles, risks[key], campaign.threshold),
        }

    truth = profiles[TARGET].to_numpy()
    personal = {
        **results,
        "gap": results["with_personal"]["profiles"]["avg_precision"]
        - results["without_personal"]["profiles"]["avg_precision"],
        "gap_interval": bootstrap_gap(truth, risks["with_personal"], risks["without_personal"]),
    }

    leakage = {name: compare_splits(model, Xtr, ytr, ftr)
               for name, model in fitted["with_personal"].items()}
    leakage["XGBoost (default settings)"] = compare_splits(tutorial_model(), Xtr, ytr, ftr)

    features, winner = FEATURE_SETS[DEPLOYED], results[DEPLOYED]["winner"]
    model, risk = fitted[DEPLOYED][winner], risks[DEPLOYED]
    one_each = ~pd.Series(fte).duplicated().to_numpy()
    result = permutation_importance(
        model, Xte.loc[one_each, features], yte[one_each], scoring="average_precision",
        n_repeats=30, random_state=SEED, n_jobs=-1,
    )
    importance = pd.Series(result.importances_mean, features).sort_values(ascending=False)

    bins = pd.cut(risk, [0, .1, .2, .3, .5, .7, 1], include_lowest=True,
                  labels=["0-10%", "10-20%", "20-30%", "30-50%", "50-70%", "70-100%"])
    calibration = pd.DataFrame({"p": risk, "y": truth}).groupby(bins, observed=True).agg(
        customers=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
    replay = simulate(campaign, risk, truth, profiles["Complain"] == 1)
    replay.pop("curve")
    summary = {
        "rows": len(X), "customers": len(first), "test_customers": len(set(fte)),
        "churn_rate_records": float(y.mean()), "churn_rate": float(truth.mean()),
        "deployed": DEPLOYED, "winner": winner, "features": features,
        "personal": personal, "leakage": leakage,
        "importance": importance.to_dict(),
        "capture": {str(s): capture_at(truth, risk, s) for s in (0.1, 0.2, 0.3)},
        "campaign": {**vars(campaign), **replay},
        "calibration": calibration.reset_index(names="band").to_dict("records"),
    }

    REPORTS.mkdir(exist_ok=True)
    MODEL_FILE.parent.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    table = profiles.copy()
    table.insert(0, "CustomerID", 50001 + first)
    table["Risk"] = risk.round(4)
    table.to_csv(REPORTS / "customers.csv", index=False)
    typical = {
        c: Xtr[c].mode()[0] if c in CATEGORICAL else float(Xtr[c].median()) for c in features
    }
    joblib.dump({
        "model": model, "name": winner, "features": features, "typical": typical,
        "threshold": campaign.threshold,
        "versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
    }, MODEL_FILE, compress=3)
    charts.leakage(leakage, REPORTS / "leakage.png")
    charts.importance(importance.rename(LABELS), REPORTS / "importance.png")
    charts.churn_by(profiles[FEATURES], profiles[TARGET], REPORTS / "who_leaves.png")
    charts.gains(truth, risk, REPORTS / "gains.png")
    print(f"Best model: {winner}. Saved to {MODEL_FILE}")


if __name__ == "__main__":
    main()

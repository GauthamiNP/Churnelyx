"""The candidate models. Each is a full pipeline, so preprocessing is learned
from training rows only."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .data import CATEGORICAL, FEATURES, NUMERIC

SEED = 42


def _pipeline(model, features) -> Pipeline:
    numeric = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
    )
    prepare = ColumnTransformer([
        ("num", numeric, [f for f in NUMERIC if f in features]),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         [f for f in CATEGORICAL if f in features]),
    ])
    return Pipeline([("prepare", prepare), ("model", model)])


def candidates(features=FEATURES) -> dict:
    """Name -> (pipeline, small tuning grid)."""
    return {
        "Logistic Regression": (
            _pipeline(LogisticRegression(max_iter=2000), features),
            {"model__C": [0.1, 1.0, 10.0]},
        ),
        "Random Forest": (
            _pipeline(RandomForestClassifier(n_estimators=300, random_state=SEED), features),
            {"model__min_samples_leaf": [1, 3, 8]},
        ),
        "Gradient Boosting": (
            _pipeline(GradientBoostingClassifier(random_state=SEED, subsample=0.8), features),
            {"model__n_estimators": [100, 300], "model__max_depth": [2, 4]},
        ),
        "XGBoost": (
            _pipeline(XGBClassifier(
                random_state=SEED, subsample=0.8, learning_rate=0.1, n_jobs=1,
            ), features),
            {"model__n_estimators": [100, 300], "model__max_depth": [2, 4]},
        ),
    }


def tutorial_model() -> Pipeline:
    """XGBoost with default settings, the model the tutorial deploys.

    Used only to measure how much copied customers inflate its score.
    """
    return _pipeline(XGBClassifier(random_state=SEED, n_jobs=1), FEATURES)

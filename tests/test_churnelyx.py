import numpy as np
import pandas as pd
import pytest

from churnelyx import predict, store
from churnelyx.app import app
from churnelyx.business import Campaign, capture_at, risk_band, simulate
from churnelyx.data import FEATURES, NUMERIC, PERSONAL, TARGET, clean, customer_families, load_raw
from churnelyx.train import by_family
from churnelyx.validate import CHOICES, RANGES


@pytest.fixture(scope="module")
def raw():
    return load_raw()


def test_families_link_known_copies(raw):
    family = customer_families(raw)
    assert (family[:2815] == family[2815:]).all()
    assert len(set(family[[26, 1496, 2841, 4311]])) == 1
    # Copies share a label. Allow for a coincidental match or two.
    assert (raw.groupby(family)["Churn"].nunique() > 1).sum() <= 2


def test_families_catch_every_exact_duplicate(raw):
    family = customer_families(raw)
    same = raw.assign(family=family).groupby(FEATURES, dropna=False)["family"].nunique()
    assert same.max() == 1


def test_choices_match_cleaned_data(raw):
    df = clean(raw)
    for column, options in CHOICES.items():
        assert set(df[column]) == set(options)


def test_ranges_match_data(raw):
    for column in NUMERIC:
        low, high = RANGES[column]
        assert low <= raw[column].min() and raw[column].max() <= high


def test_campaign_maths():
    c = Campaign(offer_cost=10, customer_value=100, success_rate=0.5)
    assert c.threshold == 0.2
    assert c.profit([1, 1, 0, 0], [1, 0, 1, 0]) == 50 - 20


def test_capture_counts_riskiest_first():
    assert capture_at([1, 0, 1, 0], [0.9, 0.1, 0.4, 0.5], 0.5) == 0.5


def test_simulation_matches_hand_count():
    c = Campaign(offer_cost=10, customer_value=100, success_rate=0.5)
    r = simulate(c, [0.9, 0.5, 0.2, 0.1], [1, 0, 1, 1], [True, False, False, False])
    assert (r["contacted"], r["leavers"], r["leavers_reached"]) == (3, 3, 2)
    assert r["profit"] == {"model": 70, "complained": 40, "everyone": 110}
    assert r["curve"][0] == {"contacted": 0, "profit": 0}
    assert r["curve"][-1] == {"contacted": 4, "profit": 110}


def test_family_scores_count_each_customer_once():
    y, p = by_family([1, 1, 1, 0], np.array([0.9, 0.6, 0.6, 0.2]), [7, 7, 7, 3])
    assert y.tolist() == [0, 1] and p.round(2).tolist() == [0.2, 0.7]


def test_risk_bands():
    assert [risk_band(p) for p in (0.5, 0.49, 0.2, 0.19)] == ["High", "Medium", "Medium", "Low"]


def test_scored_customers_are_one_per_family_and_match_the_data(raw):
    df = store.customers()
    family = pd.Series(customer_families(raw), raw["CustomerID"])
    assert family[df["CustomerID"]].is_unique and len(df) == family.nunique()
    original = raw.set_index("CustomerID").loc[df["CustomerID"]]
    assert (original["Churn"].to_numpy() == df["Churn"].to_numpy()).all()
    assert original["Tenure"].fillna(-1).tolist() == df["Tenure"].fillna(-1).tolist()


def test_model_in_use_ignores_gender_and_marital_status():
    assert not set(PERSONAL) & set(predict.bundle()["features"])


def test_score_handles_blanks_and_reports_missing_columns(raw):
    rows = raw.head(5).copy()
    rows["Tenure"] = np.nan
    assert predict.score(rows).between(0, 1).all()
    with pytest.raises(ValueError, match="Tenure"):
        predict.score(rows.drop(columns="Tenure"))


def test_new_complaining_customer_is_riskier():
    typical = predict.bundle()["typical"]
    risky = {**typical, "Tenure": 0, "Complain": 1}
    p = predict.score(pd.DataFrame([typical, risky]))
    assert p[1] > p[0] + 0.2
    assert "Complained last month" in [r["label"] for r in predict.reasons(risky)]


@pytest.fixture
def client():
    return app.test_client()


@pytest.fixture
def details():
    return {**predict.bundle()["typical"], "Tenure": 0, "Complain": 1}


@pytest.mark.parametrize("path", [
    "/", "/customers", "/customers?page=9999", "/customers?q=zzz", "/customers/50001",
    "/analytics", "/analytics?row=Gender&column=Gender", "/analytics?row=bad",
    "/predictor", "/predictor?customer=50002", "/simulator", "/insights", "/roadmap",
])
def test_pages_load(client, path):
    page = client.get(path)
    assert page.status_code == 200 and b"Churnelyx" in page.data
    assert b"Ankit Verma" in page.data  # the data's license requires credit


def test_predictor_page(client, details):
    page = client.post("/predictor", data=details)
    assert page.status_code == 200 and b"chance of leaving" in page.data
    assert client.post("/predictor", data={**details, "Tenure": ""}).status_code == 200
    for bad in ({"Tenure": "nan"}, {"Tenure": "<b>"}, {"PreferredPaymentMode": "x"}):
        page = client.post("/predictor", data={**details, **bad})
        assert page.status_code == 400 and b"<b>" not in page.data.split(b"<form")[1]


def test_explorer_filters_and_export(client):
    df = store.customers()
    expected = ((df["Band"] == "High") & (df["Complain"] == 1)).sum()
    export = client.get("/customers.csv?band=High&complained=Yes")
    assert len(export.data.decode().strip().splitlines()) == expected + 1
    answer = client.get("/api/customers?band=High&complained=Yes&per_page=5").json
    assert answer["total"] == expected and len(answer["customers"]) == 5
    risks = [c["risk"] for c in answer["customers"]]
    assert risks == sorted(risks, reverse=True)


def test_api_predict(client, details):
    one = client.post("/api/predict", json=details).json
    assert one["reasons"] and one["contact"] is True
    assert one["churn_probability"] == pytest.approx(
        predict.score(pd.DataFrame([details]))[0], abs=1e-4)
    # A blank number is allowed, and fields the model doesn't use are ignored.
    many = client.post("/api/predict", json=[details, {**details, "Tenure": None, "Gender": "Male"}])
    assert many.status_code == 200 and len(many.json) == 2


@pytest.mark.parametrize("change", [
    {"Tenure": 999}, {"Tenure": "NaN"}, {"Tenure": [1]}, {"Tenur": 1}, {"PreferedOrderCat": ["x"]},
])
def test_api_rejects_bad_fields(client, details, change):
    answer = client.post("/api/predict", json=[details, {**details, **change}])
    assert answer.status_code == 400
    assert answer.json["details"][0]["index"] == 1
    assert list(answer.json["details"][0]["fields"]) == list(change)


def test_api_errors_are_json(client):
    for answer, code in (
        (client.post("/api/predict", data="{", content_type="application/json"), 400),
        (client.post("/api/predict", data="x"), 415),
        (client.post("/api/predict", json=[]), 400),
        (client.post("/api/predict", json=[1]), 400),
        (client.get("/api/nope"), 404),
        (client.get("/api/customers/1"), 404),
        (client.get("/api/customers?page=0"), 400),
        (client.post("/api/simulate", json={"success_rate": 0}), 400),
    ):
        assert answer.status_code == code and answer.json["error"]


def test_api_simulate_agrees_with_report(client):
    result = client.post("/api/simulate", json={}).json
    saved = store.metrics()["campaign"]
    assert result["profit"] == saved["profit"] and result["contacted"] == saved["contacted"]


def test_api_reads(client):
    assert client.get("/api/health").json["status"] == "ok"
    assert client.get("/api/model").json["features"] == predict.bundle()["features"]
    assert client.get("/api/customers/50001").json["left"] is bool(store.find(50001)[TARGET])
    assert client.get("/api/").status_code == 200

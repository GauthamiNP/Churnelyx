"""REST API, served under /api. It has no login: add one before using real customer data."""
import pandas as pd
from flask import Blueprint, jsonify, request
from werkzeug.exceptions import HTTPException

from . import store
from .business import Campaign, risk_band, simulate
from .data import TARGET
from .predict import bundle, reasons, score
from .validate import customer, number

api = Blueprint("api", __name__, url_prefix="/api")
MAX_BATCH, MAX_PAGE = 1000, 200

ENDPOINTS = {
    "GET /api/health": "Is the service running?",
    "GET /api/model": "Which model is in use, what it needs, and how well it scores",
    "GET /api/customers": "Past customers. Filters: q, band, complained, tenure, category, "
                          "sort, page, per_page",
    "GET /api/customers/<id>": "One past customer",
    "POST /api/predict": f"Score one customer (object) or up to {MAX_BATCH} (list)",
    "POST /api/simulate": "Replay a campaign: offer_cost, customer_value, success_rate",
}
# name: (lowest, highest) accepted by the simulator
CAMPAIGN_LIMITS = {
    "offer_cost": (0, 1_000_000), "customer_value": (0.01, 1_000_000), "success_rate": (0.01, 1),
}


def problem(message, status=400, **extra):
    return jsonify(error=message, **extra), status


@api.errorhandler(HTTPException)
def http_error(error):
    return problem(error.description, error.code)


@api.get("/")
def index():
    return jsonify(name="Churnelyx", endpoints=ENDPOINTS)


@api.get("/health")
def health():
    return jsonify(status="ok", model=bundle()["name"])


@api.get("/model")
def model():
    m = store.metrics()
    return jsonify(
        name=m["winner"], features=bundle()["features"], cutoff=bundle()["threshold"],
        cross_validation=m["personal"][m["deployed"]]["models"][m["winner"]]["cv"]["family"],
        test=m["personal"][m["deployed"]]["models"][m["winner"]]["test"]["family"],
    )


@api.get("/customers")
def customers():
    args = request.args
    page = number(args.get("page", 1), 1, 1_000_000)
    size = number(args.get("per_page", 50), 1, MAX_PAGE)
    if page is None or size is None:
        return problem(f"page must be 1 or more, and per_page from 1 to {MAX_PAGE}")
    page, size = int(page), int(size)
    found = store.search(**{
        k: args.get(k, "") for k in ("q", "band", "complained", "tenure", "category", "sort")
    })
    rows = found.iloc[(page - 1) * size: page * size].to_dict("records")
    return jsonify(total=len(found), page=page, per_page=size,
                   customers=[store.as_json(r) for r in rows])


@api.get("/customers/<int:customer_id>")
def one_customer(customer_id):
    row = store.find(customer_id)
    return jsonify(store.as_json(row)) if row else problem("No such customer", 404)


@api.post("/predict")
def predict():
    body = request.get_json()
    many = isinstance(body, list)
    records = body if many else [body]
    if not 1 <= len(records) <= MAX_BATCH:
        return problem(f"Send between 1 and {MAX_BATCH} customers")
    cleaned, errors = [], []
    for i, record in enumerate(records):
        values, bad = customer(record, bundle()["features"])
        cleaned.append(values)
        if bad:
            errors.append({"index": i, "fields": bad})
    if errors:
        return problem("Some fields need fixing", details=errors)
    results = [
        {"churn_probability": round(float(p), 4), "band": risk_band(p),
         "contact": bool(p >= bundle()["threshold"])}
        for p in score(pd.DataFrame(cleaned))
    ]
    if many:
        return jsonify(results)
    return jsonify({**results[0], "reasons": reasons(cleaned[0])})


@api.post("/simulate")
def run_simulation():
    body = request.get_json()
    if not isinstance(body, dict):
        return problem("Send an object")
    defaults, values, bad = vars(Campaign()), {}, {}
    for name, (low, high) in CAMPAIGN_LIMITS.items():
        values[name] = number(body.get(name, defaults[name]), low, high)
        if values[name] is None:
            bad[name] = f"must be a number from {low} to {high}"
    if bad:
        return problem("Some fields need fixing", details=bad)
    df = store.customers()
    return jsonify(simulate(Campaign(**values), df["Risk"], df[TARGET], df["Complain"] == 1))

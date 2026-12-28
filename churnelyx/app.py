"""Dashboard and API:  python -m churnelyx.app  then open http://127.0.0.1:5000"""
import pandas as pd
from flask import Flask, Response, abort, render_template, request

from . import store
from .api import ENDPOINTS, api
from .business import Campaign, risk_band
from .data import FEATURES, LABELS, PERSONAL, TARGET
from .predict import bundle, reasons, score
from .validate import CHOICES, RANGES, customer, label_errors

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
app.json.sort_keys = False
app.register_blueprint(api)
PAGE_SIZE = 25


@app.context_processor
def shared():
    return {"labels": LABELS, "risk_band": risk_band}


@app.get("/")
def overview():
    df, m = store.customers(), store.metrics()
    bands = [
        {"label": b, "customers": int((df["Band"] == b).sum()),
         "share": float((df["Band"] == b).mean()),
         "left": float(df.loc[df["Band"] == b, TARGET].mean())}
        for b in store.BANDS
    ]
    return render_template(
        "overview.html", m=m, bands=bands, tenure=store.segment("TenureGroup"),
        complained=store.segment("Complained"), typical_risk=float(df["Risk"].mean()),
        top=store.search().head(8).to_dict("records"),
    )


def explorer_filters() -> dict:
    return {k: request.args.get(k, "").strip()
            for k in ("q", "band", "complained", "tenure", "category", "sort")}


@app.get("/customers")
def explorer():
    filters = explorer_filters()
    found = store.search(**filters)
    pages = max(1, -(-len(found) // PAGE_SIZE))
    page = min(max(request.args.get("page", 1, type=int), 1), pages)
    return render_template(
        "explorer.html", filters=filters, total=len(found), page=page, pages=pages,
        rows=found.iloc[(page - 1) * PAGE_SIZE: page * PAGE_SIZE].to_dict("records"),
        left=float(found[TARGET].mean()) if len(found) else None,
        bands=store.BANDS, tenures=store.SEGMENTS["TenureGroup"][1],
        categories=CHOICES["PreferedOrderCat"],
    )


@app.get("/customers.csv")
def export():
    found = store.search(**explorer_filters()).drop(columns=["TenureGroup", "Complained"])
    return Response(found.to_csv(index=False), mimetype="text/csv", headers={
        "Content-Disposition": "attachment; filename=churnelyx-customers.csv"})


@app.get("/customers/<int:customer_id>")
def profile(customer_id):
    row = store.find(customer_id)
    if row is None:
        abort(404)
    return render_template("customer.html", c=row, features=FEATURES, personal=PERSONAL)


@app.get("/analytics")
def analytics():
    row, column = request.args.get("row"), request.args.get("column")
    row = row if row in store.SEGMENTS else "TenureGroup"
    column = column if column in store.SEGMENTS else "Complained"
    if row == column:
        column = "Complained" if row != "Complained" else "TenureGroup"
    return render_template(
        "analytics.html", row=row, column=column, table=store.cross(row, column),
        segments=store.SEGMENTS, few=store.FEW, average=store.metrics()["churn_rate"],
        charts={k: store.segment(k) for k in store.SEGMENTS},
    )


@app.route("/predictor", methods=["GET", "POST"])
def predictor():
    saved, errors, result, source = bundle(), [], None, None
    values = dict(saved["typical"])
    if request.method == "POST":
        values = request.form
        cleaned, bad = customer(values.to_dict(), saved["features"])
        errors = label_errors(bad)
        if not errors:
            p = float(score(pd.DataFrame([cleaned]))[0])
            result = {"p": p, "band": risk_band(p), "contact": p >= saved["threshold"],
                      "reasons": reasons(cleaned)}
    elif source := store.find(request.args.get("customer", 0, type=int)):
        values = {f: "" if pd.isna(source[f]) else source[f] for f in saved["features"]}
    return render_template(
        "predictor.html", values=values, errors=errors, result=result, source=source,
        features=saved["features"], choices=CHOICES, ranges=RANGES, threshold=saved["threshold"],
    ), 400 if errors else 200


@app.get("/simulator")
def simulator():
    return render_template("simulator.html", defaults=vars(Campaign()))


@app.get("/insights")
def insights():
    m = store.metrics()
    return render_template("insights.html", m=m, deployed=m["personal"][m["deployed"]],
                           names=[LABELS[f] for f in PERSONAL])


@app.get("/roadmap")
def roadmap():
    return render_template("roadmap.html", endpoints=ENDPOINTS)


@app.errorhandler(404)
def missing(_):
    if request.path.startswith("/api/"):
        return {"error": "Not found"}, 404
    return render_template("missing.html"), 404


if __name__ == "__main__":
    bundle(), store.customers(), store.metrics()  # fail now, with a clear message
    app.run(host="127.0.0.1", port=5000)

# Churnelyx

Predicts which customers are about to leave, explains why, and works out who is worth
contacting. It has a seven-page dashboard, a retention simulator and a REST API.

**[Try the live demo](https://churnelyx.onrender.com)**. If nobody has opened it recently, the
first page takes about a minute to load.

It started from Allan Ouko's tutorial
[Customer Churn Prediction Using Machine Learning](https://medium.com/@allanouko17/customer-churn-prediction-using-machine-learning-ddf4cd7c9fd4)
and uses the same dataset. It tests the models differently, for the reason below.

![Dashboard overview](reports/dashboard.png)

## Quick start

You need Python 3.12 or newer. On a Mac, XGBoost also needs `brew install libomp`.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m churnelyx.app            # then open http://127.0.0.1:5000
```

A trained model is included, so there is nothing to train first. Other commands:

```bash
python -m churnelyx.train                              # retrain, about a minute
python -m churnelyx.predict customers.csv scored.csv   # score a file
python -m pytest                                       # run the tests
```

## Put it online

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/GauthamiNP/Churnelyx)

`render.yaml` holds the setup for a free [Render](https://render.com) web service. The free
plan sleeps after 15 minutes without visitors, so the first visit after that takes about a
minute. `requirements-web.txt` lists only what the web app needs.

## Pages

| Page | What it shows |
|---|---|
| Overview | Key figures, risk levels, highest-risk customers |
| Customer Explorer | Search, filter by risk, export to CSV |
| Churn Analytics | Churn by segment, and any two segments compared |
| Churn Predictor | One customer's risk and the reasons for it |
| Retention Simulator | Profit for your own offer cost, customer value and success rate |
| Model Insights | Model comparison, the data leak, accuracy, gender and marital status |
| Roadmap | What works now and what could come next |

The dataset has no dates or revenue, so the dashboard shows no monthly trends or money
at risk. The simulator's starting figures are examples.

## The main finding: the dataset contains hidden copies

The file lists 5,630 customers, but they come from about **1,466 original customers**, most
copied four times with small changes. Every copy has its own CustomerID, so a normal
duplicate check finds nothing. With a random train/test split, a model is tested on
customers it has already seen. XGBoost with default settings scores:

| How the data is split | F1 | Accuracy |
|---|---|---|
| Randomly, as in the tutorial | 0.94 | 98% |
| By original customer | 0.61 | 88% |

![Effect of copied customers on each model](reports/leakage.png)

Churnelyx keeps all copies of a customer on the same side of every split. The rule that
finds copies (`customer_families` in `churnelyx/data.py`) was built for this one file. It is
strong evidence, not proof that every original customer has been identified.

## Results, counting each customer once

| Model | Avg. precision (cross-val.) | Avg. precision (test) | ROC AUC (test) | F1 (test) |
|---|---|---|---|---|
| Logistic Regression | 0.67 | 0.60 | 0.89 | 0.52 |
| Random Forest | 0.70 | 0.58 | 0.85 | 0.48 |
| Gradient Boosting | 0.71 | 0.59 | 0.88 | 0.55 |
| **XGBoost (used)** | **0.72** | **0.57** | **0.88** | **0.54** |

XGBoost was picked by cross-validation on the training customers. The test set has only
293 customers, and the models are too close there to call a winner. Random guessing would
score about 0.16 for average precision. Scores counted per record are on the Model Insights
page.

## Gender and marital status

The model leaves both out. Every model was tested with and without them:

- Leaving them out lowers XGBoost's average precision from 0.671 to 0.645, measured across
  all customers. The 95% range for the loss is 0.008 to 0.044, so it is small but probably real.
- False alarms for single customers, meaning offers to people who would have stayed, fall
  from 18% to 12%. For married customers they rise from 10% to 12%, and for divorced
  customers from 12% to 15%.
- Leaving them out does not guarantee equal treatment, because other fields can stand in.

To use them again, set `DEPLOYED = "with_personal"` in `churnelyx/train.py` and retrain. One
test checks that they are left out, so update it too.

## What it means for the business

- **The first two months matter most.** 48% of customers with 0-1 months of tenure left.
- **Complaints are a clear warning.** 31% of customers who complained left, against 10% of the rest.
- **A short list goes a long way.** The riskiest 20% of customers contain 69% of those who left.

![Churn rate by tenure and complaints](reports/who_leaves.png)
![Leaving customers found by contact list size](reports/gains.png)

An offer is worth making when `risk x success rate x customer value` is at least its cost.
With the example figures (cost 10, value 150, 30% success) that means a risk of 22% or
more. Replayed on the 1,466 past customers, this earns 4,460, against 1,555 for contacting
everyone who complained and a loss of 3,995 for contacting everyone.

## REST API

| Request | What it does |
|---|---|
| `GET /api/health` | Checks the service is running |
| `GET /api/model` | Model in use, its fields and scores |
| `GET /api/customers` | Past customers. Filters: `q`, `band`, `complained`, `tenure`, `category`, `sort`, `page`, `per_page` |
| `GET /api/customers/<id>` | One past customer |
| `POST /api/predict` | Scores one customer (object) or up to 1,000 (list) |
| `POST /api/simulate` | Replays a campaign: `offer_cost`, `customer_value`, `success_rate` |

```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" -d '{
  "Tenure": 0, "CityTier": 1, "WarehouseToHome": 13, "HourSpendOnApp": 3,
  "NumberOfDeviceRegistered": 4, "SatisfactionScore": 3, "NumberOfAddress": 3,
  "Complain": 1, "OrderAmountHikeFromlastYear": 15, "CouponUsed": 1, "OrderCount": 2,
  "DaySinceLastOrder": 3, "CashbackAmount": 163, "PreferredLoginDevice": "Mobile Phone",
  "PreferredPaymentMode": "Debit Card", "PreferedOrderCat": "Mobile Phone"}'
```

Field names keep the dataset's own spelling. Send `null` for a number you don't know. The
API has no login. That is fine for the public sample data, but add one before using real
customer data.

## Limits

- Importance and reasons describe the model, not what causes customers to leave. Test an
  offer on a random group before crediting it.
- Customers with higher satisfaction scores leave more often in this data, which is odd.
- The dataset does not say what unit tenure is in. Months is assumed.
- The saved model only loads with the pinned scikit-learn and XGBoost versions. With other
  versions, retrain.

## License

The code is under the [MIT License](LICENSE). The dataset is not: it is by Ankit Verma, listed
on Kaggle as [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), which means
credit the author, no commercial use, and share under the same terms. Treat
`reports/customers.csv` and the saved model the same way, since both are made from it.

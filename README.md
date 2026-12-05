# Customer Churn Prediction System

[![CI](https://github.com/MohamedAkramOkasha/Intelligent-Customer-Churn-Prediction-System/actions/workflows/ci.yml/badge.svg)](https://github.com/MohamedAkramOkasha/Intelligent-Customer-Churn-Prediction-System/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**[Live demo](https://intelligent-customer-churn-prediction-system.streamlit.app)**

Out of 7,043 telecom customers, about 1,450 are at high risk of leaving, and they account for
$0.92M of the $1.67M in yearly revenue at risk. This project finds those customers, explains why
each one is likely to leave, and tells the retention team who to call and what to offer.

**Tech stack:** XGBoost · SHAP · FastAPI · Streamlit · Docker · pytest · GitHub Actions

## Dashboard

<p align="center">
  <img src="reports/screenshots/dashboard_predictor.png" width="90%" alt="Customer predictor: churn risk gauge, SHAP drivers and recommended retention actions">
</p>
<p align="center">
  <img src="reports/screenshots/dashboard_overview.png" width="90%" alt="Executive overview: key numbers, customers by risk tier and revenue at risk by segment">
</p>

The dashboard has six pages:

1. **Executive overview:** key numbers, risk groups and revenue at risk
2. **Customer predictor:** edit a customer and see their risk, the reasons and a retention plan
3. **Retention planner:** campaign ROI calculator and a downloadable call list
4. **Batch scoring:** upload a CSV (a sample is available to download) and get scores back
5. **Model performance:** model comparison, calibration and the profit cutoff
6. **Explainability:** SHAP charts and a feature explorer

## Key takeaways

- Month-to-month contracts churn at 43% vs 3% on two-year contracts, so contract upgrades are the
  strongest retention lever.
- A profit-optimised cutoff contacts 31% fewer customers (328 vs 477) and earns more ($7,546 vs
  $6,379).
- Predicted probabilities are well calibrated: within 1.5 points of the observed rate in every
  risk tier.

## Segments and retention suggestions

Each customer is placed in one of four groups, based on churn risk and how much they pay:

| | Pays more | Pays less |
|---|---|---|
| **High risk** | Priority Rescue: personal call within 48h | Cost-Efficient Save: cheap automated offers |
| **Low risk** | Loyal VIP: loyalty perks | Stable: upsell |

The 1,096 customers in Priority Rescue alone account for about $778K of yearly revenue at risk.

For each customer, the system picks retention actions from a list of 11, such as moving to a
1-year contract, an autopay credit or a tech-support trial. It skips actions that don't apply
(it won't offer a contract upgrade to someone already on a 2-year contract), then ranks the rest
by the reasons behind that customer's prediction.

## Who should we contact?

The F1-based cutoff (0.35) treats every missed churner and every false alarm the same. A real
campaign is about money, so I added a second cutoff that maximises profit. It takes into account:

- the cost of each contact ($40)
- how many churners the campaign actually keeps (25%)
- profit margin rather than revenue (50%)
- the discount we give (15% for 3 months), including to customers who would have stayed anyway

On the test set:

| Cutoff | Customers contacted | Churners reached | Net profit |
|---|---|---|---|
| F1 (0.35) | 477 | 276 | $6,379 |
| Profit (0.46) | 328 | 213 | $7,546 |

Contacting fewer people makes more money, because borderline customers cost more in calls and
wasted discounts than they bring back. These are illustrative assumptions. In the dashboard you
can change all of them and the cutoff updates live.

<p align="center">
  <img src="reports/screenshots/profit_threshold.png" width="85%" alt="F1 vs profit-optimal cutoff and the net profit curve">
</p>

## What drives churn

| Factor | Highest observed churn rate | Lowest observed churn rate |
|---|---|---|
| Contract | Month-to-month: 43% | Two year: 3% |
| Payment method | Electronic check: 45% | Credit card (auto): 15% |
| Internet | Fiber optic: 42% | No internet: 7% |
| Tech support | No: 42% | Yes: 15% |
| Tenure | First year: 47% | After first year: 17% |

These are the actual churn rates in the data. The dashboard's feature explorer shows the model's
average *predicted* probability instead, so a number can differ by a point (for example 4% for
two-year contracts).

Month-to-month customers on fiber churn at about 55%. Gender and phone service make almost no
difference.

<p align="center">
  <img src="reports/figures/shap_importance_bar.png" width="65%" alt="Most important features (SHAP)">
</p>

## Model results

I tuned four models with 5-fold cross-validation on 80% of the data, picked the winner by its
cross-validation score, and only then checked it once on the remaining 20%.

| Model | CV ROC-AUC | Test ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|
| **XGBoost** (used) | 0.851 | 0.846 | 0.74 | 0.58 | 0.65 |
| Logistic Regression | 0.847 | 0.845 | 0.75 | 0.54 | 0.63 |
| Random Forest | 0.847 | 0.845 | 0.79 | 0.53 | 0.64 |
| Decision Tree | 0.830 | 0.827 | 0.79 | 0.51 | 0.62 |

The model catches 74% of the customers who leave. If you contact only the riskiest 20% of
customers, you reach half of all churners.

The top three models score almost the same, which is normal for this dataset. I kept XGBoost
because it came out slightly ahead, but logistic regression would be a fine choice where a simpler
model is preferred.

## Explaining each prediction

Every prediction comes with its main reasons, calculated with SHAP. Red bars push the risk up,
blue bars push it down, and the actions on the right are ranked by the reasons they address.

<p align="center">
  <img src="reports/screenshots/shap_drivers.png" width="85%" alt="SHAP churn drivers for one customer next to the recommended actions">
</p>

## How it works

```mermaid
flowchart LR
    A[(Telco CSV)] --> B[Clean data]
    B --> C[Feature engineering]
    C --> D[Train & compare 4 models]
    D --> E[[Saved model]]
    E --> F[ChurnService]
    F --> G[FastAPI]
    F --> H[Streamlit dashboard]
```

The API and the dashboard both go through the same `ChurnService` class, so they always give the
same answer for the same customer.

## Running it

The live demo runs on Streamlit Community Cloud and may take about 30 seconds to wake up after
inactivity.

### With Docker

```bash
git clone https://github.com/MohamedAkramOkasha/Intelligent-Customer-Churn-Prediction-System.git
cd Intelligent-Customer-Churn-Prediction-System
cp .env.example .env    # then set CHURN_API_KEY to any long random string
docker compose up --build
```

- Dashboard: http://localhost:8501
- API docs: http://localhost:8000/docs

### Without Docker

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

export PYTHONPATH=src              # Windows PowerShell: $env:PYTHONPATH="src"
export CHURN_API_KEY=my-secret     # Windows PowerShell: $env:CHURN_API_KEY="my-secret"

streamlit run dashboard/app.py     # dashboard
uvicorn api.main:app --reload      # API (in a second terminal)
```

The trained model is already in `models/`. To retrain it, run `python -m churn.train` (about
2.5 minutes, or add `--fast` for a quick run). The `Makefile` has shortcuts for all of this.

## API

All endpoints except `/health` need an `X-API-Key` header that matches `CHURN_API_KEY`.

| Method | Endpoint | What it does |
|---|---|---|
| GET | `/health` | Checks the service is up |
| GET | `/model/info` | Model name, cutoff and test scores |
| GET | `/model/feature-importance` | Most important features overall |
| POST | `/predict` | Scores one customer, with reasons and a retention plan |
| POST | `/predict/batch` | Scores up to 5,000 customers |

```bash
curl -X POST http://localhost:8000/predict -H "X-API-Key: $CHURN_API_KEY" \
  -H "Content-Type: application/json" -d '{
  "customerID": "DEMO-001", "gender": "Female", "SeniorCitizen": "No", "Partner": "No",
  "Dependents": "No", "tenure": 3, "PhoneService": "Yes", "MultipleLines": "No",
  "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "No",
  "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
  "MonthlyCharges": 89.1, "TotalCharges": 265.3}'
```

This customer comes back with a 75% churn risk, in the Priority Rescue group. The top reasons are
a new account with high charges, a month-to-month contract and fiber internet.

## Project structure

```
api/          FastAPI app
dashboard/    Streamlit app and charts
src/churn/    data cleaning, features, training, SHAP, segments, recommendations, economics
notebooks/    EDA notebook
models/       trained model and results
reports/      figures, screenshots and calibration report
tests/        57 tests (pytest)
```

## Tests

```bash
pytest
```

The tests cover data cleaning, features, segments, recommendations, the profit calculations,
every API endpoint (including authentication) and all six dashboard pages. CI runs them on every
push and also builds and checks the Docker image.

## Limitations

- The data is a single snapshot, so the model predicts *whether* a customer leaves, not *when*.
- The retention actions and their costs are assumptions. In a real business they should be tested
  with A/B experiments.
- SHAP shows what drives the prediction, not what will change the customer's mind. An uplift model
  would be the next step for that.

## License

[MIT](LICENSE). Dataset by IBM.

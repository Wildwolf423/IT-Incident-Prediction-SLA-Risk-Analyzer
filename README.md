# IT Incident Prediction & SLA Risk Analyzer

An end-to-end data science, backend, and dashboard project that predicts whether an IT support incident is at risk of breaching SLA. The project is built to look like a realistic IT operations decision-support tool, not a standalone notebook.

## Business Problem

Application support and IT service desk teams often manage more open incidents than they can manually inspect. SLA breaches are expensive because they damage trust, trigger escalations, and create avoidable operational pressure. This project predicts SLA breach risk early so teams can prioritize the right incidents before they miss target.

## Why This Project Matters

The goal is not only to train a classifier. The project turns a machine learning model into a usable product surface with a REST API, a Streamlit dashboard, tests, Docker support, and documentation that an operations stakeholder could understand.

## Tech Stack

- Backend/API: Python, FastAPI, Pydantic, Uvicorn
- Machine Learning: pandas, scikit-learn, joblib
- Dashboard: Streamlit
- Testing: pytest
- DevOps: Docker, docker-compose

## Architecture

```text
Synthetic/Raw Incident Data
        |
        v
Preprocessing Pipeline
        |
        v
Model Training
        |
        v
Saved Artifacts
        |
        v
FastAPI Prediction API
        |
        v
Streamlit Dashboard / API Consumers
```

More detail is available in `docs/architecture.md`.

## Dataset Explanation

The project generates a synthetic ServiceNow-like incident dataset with at least 5,000 rows. It includes ticket category, subcategory, priority, impact, urgency, assignment group, channel, creation timing, reassignment count, update count, customer type, affected users, previous incident volume, resolution time, SLA target, and SLA breach outcome.

The synthetic logic intentionally reflects realistic ITSM patterns:

- Critical and high-priority tickets usually have shorter SLA targets.
- More reassignments increase breach probability.
- Weekend and after-hours incidents have higher risk.
- Application, Network, and Security incidents are riskier.
- Higher affected-user counts increase operational risk.
- Noise is added so the prediction problem is not trivial.

## Machine Learning Approach

The training pipeline:

1. Loads the incident dataset.
2. Splits data into train and test sets.
3. Applies `OneHotEncoder` to categorical features.
4. Applies median imputation and `StandardScaler` to numeric features.
5. Trains Logistic Regression, Random Forest, and Gradient Boosting.
6. Evaluates accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrix.
7. Selects the best model mainly by recall and F1-score.
8. Saves the model, preprocessor, and metrics.

`resolution_time_hours` is excluded from model inputs because it would only be known after resolution. Including it would create data leakage.

## Metrics

Metrics are written to `ml/artifacts/metrics.json` after training. Recall is especially important in this project because missing a ticket that will breach SLA is usually more costly than flagging a few tickets that turn out to be safe.

## API Endpoints

- `GET /` returns project name and status.
- `GET /health` returns API health and model artifact status.
- `POST /predict-sla-risk` returns SLA breach probability, risk level, recommended action, and reason codes.
- `GET /model-metrics` returns saved model metrics.
- `GET /feature-importance` returns top model features when available.

## Example Request

```json
{
  "category": "Application",
  "subcategory": "Login issue",
  "priority": "High",
  "impact": "Medium",
  "urgency": "High",
  "assignment_group": "Application Support",
  "channel": "Portal",
  "created_hour": 9,
  "created_day_of_week": "Monday",
  "is_weekend": false,
  "number_of_reassignments": 3,
  "number_of_updates": 5,
  "customer_type": "Internal",
  "affected_users": 25,
  "previous_incidents_for_service": 12,
  "sla_target_hours": 8
}
```

## Example Response

```json
{
  "sla_breach_probability": 0.78,
  "risk_level": "High",
  "recommended_action": "Escalate to second-level support and monitor closely.",
  "reason_codes": [
    "High number of reassignments",
    "Application category has elevated historical SLA risk",
    "High number of affected users"
  ]
}
```

## Dashboard

The Streamlit dashboard provides:

- KPI cards for total incidents, breach rate, average resolution time, and average reassignment count.
- SLA breach rate by category and priority.
- Average resolution time by assignment group.
- Ticket volume by day of week.
- A prediction form for scoring a new incident.

## How to Run Locally

Create or activate a Python environment, then install dependencies:

```bash
python -m pip install -r requirements.txt
```

Create dataset:

```bash
python ml/src/data_generation.py
```

Train model:

```bash
python ml/src/train_model.py
```

Run API:

```bash
uvicorn app.main:app --reload
```

Run dashboard:

```bash
streamlit run dashboard/streamlit_app.py
```

Run tests:

```bash
pytest
```

## How to Run with Docker

```bash
docker-compose up --build
```

The API will be available at `http://localhost:8000` and the dashboard at `http://localhost:8501`.

## Testing

The test suite validates API health, root, prediction, model metrics, prediction service behavior, and recommendation thresholds.

```bash
pytest
```

## Screenshots

Screenshots can be added here after running the dashboard locally.

## Limitations

- The dataset is synthetic, so the measured performance should not be interpreted as production accuracy.
- The model uses static ticket attributes and does not consume live work notes or assignment queue state.
- Reason codes are rule-based and designed for usability, not causal explanation.
- Docker validation requires Docker Desktop or another compatible Docker runtime.

## Future Improvements

- Train on anonymized historical ITSM data.
- Add threshold tuning based on business cost of false negatives and false positives.
- Add SHAP-based explanations.
- Add model monitoring and drift detection.
- Add CI checks and deployment workflow.
- Add authentication and audit logging for production API use.

## Interview Talking Points

"I built this project because in application support environments, SLA breaches are expensive and often preventable. The goal was not only to train a model, but to create an end-to-end decision-support system with an API and dashboard."

Useful points to discuss:

- Recall matters because missing a high-risk ticket can lead directly to SLA breach, escalation, and customer impact.
- Data leakage was avoided by excluding `resolution_time_hours`, because that value is only known after the ticket is resolved.
- Categorical features were encoded with `OneHotEncoder` inside a `ColumnTransformer`, which keeps preprocessing reproducible between training and inference.
- The trained model and preprocessor are persisted with joblib and served through FastAPI.
- The dashboard translates the model into business-facing KPIs and a practical prediction form.
- In production, this should be improved with real ITSM data, threshold calibration, monitoring, access control, and feedback loops from resolved incidents.

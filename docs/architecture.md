# Architecture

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

## Components

- `ml/src/data_generation.py` creates a ServiceNow-like synthetic incident dataset.
- `ml/src/train_model.py` fits preprocessing, trains candidate models, evaluates them, and saves artifacts.
- `app/` serves the trained model through FastAPI.
- `dashboard/streamlit_app.py` gives support and operations users a dashboard and prediction form.
- `docs/` captures API usage, model assumptions, and project context for portfolio review.

from fastapi import FastAPI

from app.api.routes import router

app = FastAPI(
    title="IT Incident Prediction & SLA Risk Analyzer",
    description="Predict SLA breach risk for IT support incidents.",
    version="1.0.0",
)

app.include_router(router)

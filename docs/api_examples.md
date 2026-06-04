# API Examples

## Health

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "healthy",
  "model_loaded": true
}
```

## Predict SLA Risk

```bash
curl -X POST http://localhost:8000/predict-sla-risk \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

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

## Model Metrics

```bash
curl http://localhost:8000/model-metrics
```

## Feature Importance

```bash
curl http://localhost:8000/feature-importance
```

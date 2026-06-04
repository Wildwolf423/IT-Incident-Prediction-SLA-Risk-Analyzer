from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ML_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ML_ROOT / "data" / "raw" / "incidents.csv"

CATEGORY_SUBCATEGORIES = {
    "Application": ["Login issue", "Slow performance", "Data sync failure", "Workflow error"],
    "Network": ["VPN outage", "Packet loss", "Wi-Fi issue", "DNS failure"],
    "Security": ["Access review", "Suspicious login", "Malware alert", "Phishing report"],
    "Hardware": ["Laptop failure", "Peripheral issue", "Printer offline", "Disk warning"],
    "Database": ["Query timeout", "Backup failure", "Replication lag", "Connection pool"],
    "Service Request": ["Access request", "Software install", "Password reset", "New starter"],
}

ASSIGNMENT_GROUPS = {
    "Application": "Application Support",
    "Network": "Network Operations",
    "Security": "Security Operations",
    "Hardware": "Workplace Support",
    "Database": "Database Administration",
    "Service Request": "Service Desk",
}

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
PRIORITIES = ["Critical", "High", "Medium", "Low"]
IMPACTS = ["High", "Medium", "Low"]
URGENCIES = ["High", "Medium", "Low"]
CHANNELS = ["Portal", "Email", "Phone", "Monitoring", "Chat"]
CUSTOMER_TYPES = ["Internal", "External", "Executive", "Partner"]


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-value))


def _sla_target_for_priority(priority: str, rng: np.random.Generator) -> float:
    base_targets = {"Critical": 4, "High": 8, "Medium": 24, "Low": 72}
    jitter = rng.choice([-1, 0, 1, 2], p=[0.1, 0.55, 0.25, 0.1])
    return max(2, base_targets[priority] + jitter)


def generate_incidents(n_rows: int = 5_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    category_values = np.array(list(CATEGORY_SUBCATEGORIES.keys()))
    categories = rng.choice(
        category_values,
        size=n_rows,
        p=[0.24, 0.16, 0.12, 0.14, 0.14, 0.20],
    )
    subcategories = [rng.choice(CATEGORY_SUBCATEGORIES[category]) for category in categories]
    assignment_groups = [ASSIGNMENT_GROUPS[category] for category in categories]

    priorities = rng.choice(PRIORITIES, size=n_rows, p=[0.07, 0.18, 0.45, 0.30])
    impacts = rng.choice(IMPACTS, size=n_rows, p=[0.22, 0.48, 0.30])
    urgencies = rng.choice(URGENCIES, size=n_rows, p=[0.26, 0.44, 0.30])
    channels = rng.choice(CHANNELS, size=n_rows, p=[0.40, 0.22, 0.14, 0.16, 0.08])
    customer_types = rng.choice(CUSTOMER_TYPES, size=n_rows, p=[0.70, 0.14, 0.07, 0.09])
    days = rng.choice(DAYS, size=n_rows, p=[0.17, 0.17, 0.17, 0.17, 0.16, 0.08, 0.08])
    is_weekend = np.isin(days, ["Saturday", "Sunday"])

    hour_weights = np.array(
        [
            0.015,
            0.010,
            0.008,
            0.007,
            0.007,
            0.010,
            0.018,
            0.030,
            0.055,
            0.075,
            0.080,
            0.075,
            0.065,
            0.065,
            0.070,
            0.075,
            0.075,
            0.060,
            0.045,
            0.035,
            0.025,
            0.020,
            0.015,
            0.010,
        ]
    )
    created_hours = rng.choice(np.arange(24), size=n_rows, p=hour_weights / hour_weights.sum())

    number_of_reassignments = rng.poisson(lam=1.1, size=n_rows)
    number_of_reassignments += np.isin(categories, ["Application", "Network", "Security"]).astype(int) * rng.binomial(1, 0.35, n_rows)
    number_of_updates = rng.poisson(lam=3.5, size=n_rows) + number_of_reassignments
    affected_users = np.clip(
        rng.lognormal(mean=2.2, sigma=0.9, size=n_rows).round().astype(int),
        1,
        500,
    )
    previous_incidents = rng.poisson(
        lam=7 + np.isin(categories, ["Application", "Network"]).astype(int) * 4,
        size=n_rows,
    )
    sla_targets = np.array([_sla_target_for_priority(priority, rng) for priority in priorities], dtype=float)

    category_risk = pd.Series(categories).map(
        {
            "Application": 0.55,
            "Network": 0.45,
            "Security": 0.50,
            "Hardware": 0.05,
            "Database": 0.25,
            "Service Request": -0.55,
        }
    ).to_numpy()
    priority_risk = pd.Series(priorities).map({"Critical": 0.65, "High": 0.45, "Medium": 0.05, "Low": -0.45}).to_numpy()
    impact_risk = pd.Series(impacts).map({"High": 0.40, "Medium": 0.10, "Low": -0.15}).to_numpy()
    urgency_risk = pd.Series(urgencies).map({"High": 0.35, "Medium": 0.10, "Low": -0.20}).to_numpy()
    customer_risk = pd.Series(customer_types).map({"Executive": 0.35, "External": 0.20, "Partner": 0.10, "Internal": 0.0}).to_numpy()

    after_hours = ((created_hours < 7) | (created_hours > 18)).astype(int)
    logit = (
        -2.20
        + category_risk
        + priority_risk
        + impact_risk
        + urgency_risk
        + customer_risk
        + 0.38 * number_of_reassignments
        + 0.18 * np.log1p(number_of_updates)
        + 0.32 * is_weekend.astype(int)
        + 0.18 * after_hours
        + 0.22 * np.log1p(affected_users)
        + 0.035 * previous_incidents
        - 0.018 * sla_targets
        + rng.normal(0, 0.65, n_rows)
    )
    breach_probability = _sigmoid(logit)
    sla_breached = rng.binomial(1, breach_probability)

    base_resolution_ratio = rng.normal(loc=0.58, scale=0.18, size=n_rows)
    breach_multiplier = rng.uniform(1.05, 2.8, size=n_rows)
    non_breach_multiplier = np.clip(base_resolution_ratio, 0.10, 0.98)
    resolution_time = np.where(
        sla_breached == 1,
        sla_targets * breach_multiplier,
        sla_targets * non_breach_multiplier,
    )
    resolution_time += number_of_reassignments * rng.uniform(0.4, 1.4, n_rows)
    resolution_time = np.maximum(0.25, resolution_time).round(2)

    return pd.DataFrame(
        {
            "incident_id": [f"INC{100000 + idx}" for idx in range(n_rows)],
            "category": categories,
            "subcategory": subcategories,
            "priority": priorities,
            "impact": impacts,
            "urgency": urgencies,
            "assignment_group": assignment_groups,
            "channel": channels,
            "created_hour": created_hours,
            "created_day_of_week": days,
            "is_weekend": is_weekend,
            "number_of_reassignments": number_of_reassignments,
            "number_of_updates": number_of_updates,
            "customer_type": customer_types,
            "affected_users": affected_users,
            "previous_incidents_for_service": previous_incidents,
            "resolution_time_hours": resolution_time,
            "sla_target_hours": sla_targets,
            "sla_breached": sla_breached,
        }
    )


def main() -> None:
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = generate_incidents()
    data.to_csv(RAW_DATA_PATH, index=False)
    breach_rate = data["sla_breached"].mean()
    print(f"Generated {len(data):,} incidents at {RAW_DATA_PATH}")
    print(f"SLA breach rate: {breach_rate:.1%}")


if __name__ == "__main__":
    main()

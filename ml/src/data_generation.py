from __future__ import annotations

import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from shared.domain import (
    ASSIGNMENT_GROUP_BY_CATEGORY,
    CATEGORY_OPTIONS,
    CATEGORY_SUBCATEGORIES,
    CHANNEL_OPTIONS,
    CUSTOMER_TYPE_OPTIONS,
    DAY_OPTIONS,
    IMPACT_OPTIONS,
    PRIORITY_OPTIONS,
    SLA_TARGET_BY_PRIORITY,
    URGENCY_OPTIONS,
    WEEKEND_DAYS,
)
from shared.paths import RAW_DATA_PATH

CATEGORY_PROBABILITIES = [0.24, 0.16, 0.12, 0.14, 0.14, 0.20]
PRIORITY_PROBABILITIES = [0.07, 0.18, 0.45, 0.30]
IMPACT_PROBABILITIES = [0.22, 0.48, 0.30]
URGENCY_PROBABILITIES = [0.26, 0.44, 0.30]
CHANNEL_PROBABILITIES = [0.40, 0.22, 0.14, 0.16, 0.08]
CUSTOMER_TYPE_PROBABILITIES = [0.70, 0.14, 0.07, 0.09]
DAY_PROBABILITIES = [0.17, 0.17, 0.17, 0.17, 0.16, 0.08, 0.08]

HOUR_WEIGHTS = np.array(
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

CATEGORY_RISK = {
    "Application": 0.55,
    "Network": 0.45,
    "Security": 0.50,
    "Hardware": 0.05,
    "Database": 0.25,
    "Service Request": -0.55,
}
PRIORITY_RISK = {"Critical": 0.65, "High": 0.45, "Medium": 0.05, "Low": -0.45}
IMPACT_RISK = {"High": 0.40, "Medium": 0.10, "Low": -0.15}
URGENCY_RISK = {"High": 0.35, "Medium": 0.10, "Low": -0.20}
CUSTOMER_TYPE_RISK = {"Executive": 0.35, "External": 0.20, "Partner": 0.10, "Internal": 0.0}


def _choice(
    rng: np.random.Generator,
    values: tuple[str, ...],
    n_rows: int,
    probabilities: list[float],
) -> np.ndarray:
    return rng.choice(np.array(values), size=n_rows, p=probabilities)


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-value))


def _sla_target_for_priority(priority: str, rng: np.random.Generator) -> float:
    jitter = rng.choice([-1, 0, 1, 2], p=[0.1, 0.55, 0.25, 0.1])
    return max(2, SLA_TARGET_BY_PRIORITY[priority] + jitter)


def _map_risk(values: np.ndarray, risk_scores: dict[str, float]) -> np.ndarray:
    return pd.Series(values).map(risk_scores).to_numpy()


def _generate_ticket_attributes(
    n_rows: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray | list[str]]:
    categories = _choice(rng, CATEGORY_OPTIONS, n_rows, CATEGORY_PROBABILITIES)
    days = _choice(rng, DAY_OPTIONS, n_rows, DAY_PROBABILITIES)
    priorities = _choice(rng, PRIORITY_OPTIONS, n_rows, PRIORITY_PROBABILITIES)

    return {
        "categories": categories,
        "subcategories": [rng.choice(CATEGORY_SUBCATEGORIES[category]) for category in categories],
        "assignment_groups": [ASSIGNMENT_GROUP_BY_CATEGORY[category] for category in categories],
        "priorities": priorities,
        "impacts": _choice(rng, IMPACT_OPTIONS, n_rows, IMPACT_PROBABILITIES),
        "urgencies": _choice(rng, URGENCY_OPTIONS, n_rows, URGENCY_PROBABILITIES),
        "channels": _choice(rng, CHANNEL_OPTIONS, n_rows, CHANNEL_PROBABILITIES),
        "customer_types": _choice(
            rng,
            CUSTOMER_TYPE_OPTIONS,
            n_rows,
            CUSTOMER_TYPE_PROBABILITIES,
        ),
        "days": days,
        "is_weekend": np.isin(days, list(WEEKEND_DAYS)),
        "created_hours": rng.choice(
            np.arange(24),
            size=n_rows,
            p=HOUR_WEIGHTS / HOUR_WEIGHTS.sum(),
        ),
    }


def _generate_workload_signals(
    categories: np.ndarray,
    n_rows: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    number_of_reassignments = rng.poisson(lam=1.1, size=n_rows)
    riskier_category = np.isin(categories, ["Application", "Network", "Security"]).astype(int)
    number_of_reassignments += riskier_category * rng.binomial(1, 0.35, n_rows)

    return {
        "number_of_reassignments": number_of_reassignments,
        "number_of_updates": rng.poisson(lam=3.5, size=n_rows) + number_of_reassignments,
        "affected_users": np.clip(
            rng.lognormal(mean=2.2, sigma=0.9, size=n_rows).round().astype(int),
            1,
            500,
        ),
        "previous_incidents": rng.poisson(
            lam=7 + np.isin(categories, ["Application", "Network"]).astype(int) * 4,
            size=n_rows,
        ),
    }


def _calculate_breach_probability(
    attributes: dict[str, np.ndarray | list[str]],
    workload: dict[str, np.ndarray],
    sla_targets: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    created_hours = attributes["created_hours"]
    after_hours = ((created_hours < 7) | (created_hours > 18)).astype(int)

    logit = (
        -2.20
        + _map_risk(attributes["categories"], CATEGORY_RISK)
        + _map_risk(attributes["priorities"], PRIORITY_RISK)
        + _map_risk(attributes["impacts"], IMPACT_RISK)
        + _map_risk(attributes["urgencies"], URGENCY_RISK)
        + _map_risk(attributes["customer_types"], CUSTOMER_TYPE_RISK)
        + 0.38 * workload["number_of_reassignments"]
        + 0.18 * np.log1p(workload["number_of_updates"])
        + 0.32 * attributes["is_weekend"].astype(int)
        + 0.18 * after_hours
        + 0.22 * np.log1p(workload["affected_users"])
        + 0.035 * workload["previous_incidents"]
        - 0.018 * sla_targets
        + rng.normal(0, 0.65, len(sla_targets))
    )
    return _sigmoid(logit)


def _generate_resolution_times(
    sla_targets: np.ndarray,
    sla_breached: np.ndarray,
    number_of_reassignments: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    base_resolution_ratio = rng.normal(loc=0.58, scale=0.18, size=len(sla_targets))
    breach_multiplier = rng.uniform(1.05, 2.8, size=len(sla_targets))
    non_breach_multiplier = np.clip(base_resolution_ratio, 0.10, 0.98)
    resolution_time = np.where(
        sla_breached == 1,
        sla_targets * breach_multiplier,
        sla_targets * non_breach_multiplier,
    )
    resolution_time += number_of_reassignments * rng.uniform(0.4, 1.4, len(sla_targets))
    return np.maximum(0.25, resolution_time).round(2)


def generate_incidents(n_rows: int = 5_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    attributes = _generate_ticket_attributes(n_rows, rng)
    workload = _generate_workload_signals(attributes["categories"], n_rows, rng)
    sla_targets = np.array(
        [_sla_target_for_priority(priority, rng) for priority in attributes["priorities"]],
        dtype=float,
    )
    breach_probability = _calculate_breach_probability(attributes, workload, sla_targets, rng)
    sla_breached = rng.binomial(1, breach_probability)
    resolution_time = _generate_resolution_times(
        sla_targets,
        sla_breached,
        workload["number_of_reassignments"],
        rng,
    )

    return pd.DataFrame(
        {
            "incident_id": [f"INC{100000 + idx}" for idx in range(n_rows)],
            "category": attributes["categories"],
            "subcategory": attributes["subcategories"],
            "priority": attributes["priorities"],
            "impact": attributes["impacts"],
            "urgency": attributes["urgencies"],
            "assignment_group": attributes["assignment_groups"],
            "channel": attributes["channels"],
            "created_hour": attributes["created_hours"],
            "created_day_of_week": attributes["days"],
            "is_weekend": attributes["is_weekend"],
            "number_of_reassignments": workload["number_of_reassignments"],
            "number_of_updates": workload["number_of_updates"],
            "customer_type": attributes["customer_types"],
            "affected_users": workload["affected_users"],
            "previous_incidents_for_service": workload["previous_incidents"],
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

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api.schemas import IncidentRequest
from app.core.config import settings
from app.services.prediction_service import predict_sla_risk

CATEGORY_SUBCATEGORY_OPTIONS = {
    "Application": ["Login issue", "Slow performance", "Data sync failure", "Workflow error"],
    "Network": ["VPN outage", "Packet loss", "Wi-Fi issue", "DNS failure"],
    "Security": ["Access review", "Suspicious login", "Malware alert", "Phishing report"],
    "Hardware": ["Laptop failure", "Peripheral issue", "Printer offline", "Disk warning"],
    "Database": ["Query timeout", "Backup failure", "Replication lag", "Connection pool"],
    "Service Request": ["Access request", "Software install", "Password reset", "New starter"],
}

ASSIGNMENT_GROUPS = [
    "Application Support",
    "Network Operations",
    "Security Operations",
    "Workplace Support",
    "Database Administration",
    "Service Desk",
]

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@st.cache_data
def load_incidents() -> pd.DataFrame:
    return pd.read_csv(settings.raw_data_path)


def render_kpis(data: pd.DataFrame) -> None:
    total_incidents = len(data)
    breach_rate = data["sla_breached"].mean()
    avg_resolution = data["resolution_time_hours"].mean()
    avg_reassignments = data["number_of_reassignments"].mean()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total incidents", f"{total_incidents:,}")
    col2.metric("SLA breach rate", f"{breach_rate:.1%}")
    col3.metric("Avg resolution time", f"{avg_resolution:.1f}h")
    col4.metric("Avg reassignments", f"{avg_reassignments:.1f}")


def render_charts(data: pd.DataFrame) -> None:
    col1, col2 = st.columns(2)
    category_rate = data.groupby("category")["sla_breached"].mean().sort_values(ascending=False)
    priority_rate = data.groupby("priority")["sla_breached"].mean().reindex(["Critical", "High", "Medium", "Low"])
    col1.subheader("SLA breach rate by category")
    col1.bar_chart(category_rate)
    col2.subheader("SLA breach rate by priority")
    col2.bar_chart(priority_rate)

    col3, col4 = st.columns(2)
    resolution_by_group = (
        data.groupby("assignment_group")["resolution_time_hours"]
        .mean()
        .sort_values(ascending=False)
    )
    volume_by_day = data["created_day_of_week"].value_counts().reindex(DAYS)
    col3.subheader("Avg resolution time by assignment group")
    col3.bar_chart(resolution_by_group)
    col4.subheader("Ticket volume by day of week")
    col4.bar_chart(volume_by_day)


def render_prediction_form() -> None:
    st.header("SLA risk prediction")

    with st.form("incident_form"):
        col1, col2, col3 = st.columns(3)
        category = col1.selectbox("Category", list(CATEGORY_SUBCATEGORY_OPTIONS.keys()))
        subcategory = col2.selectbox("Subcategory", CATEGORY_SUBCATEGORY_OPTIONS[category])
        priority = col3.selectbox("Priority", ["Critical", "High", "Medium", "Low"], index=1)

        col4, col5, col6 = st.columns(3)
        impact = col4.selectbox("Impact", ["High", "Medium", "Low"], index=1)
        urgency = col5.selectbox("Urgency", ["High", "Medium", "Low"], index=0)
        assignment_group = col6.selectbox("Assignment group", ASSIGNMENT_GROUPS)

        col7, col8, col9 = st.columns(3)
        channel = col7.selectbox("Channel", ["Portal", "Email", "Phone", "Monitoring", "Chat"])
        created_day = col8.selectbox("Created day", DAYS)
        created_hour = col9.slider("Created hour", 0, 23, 9)

        col10, col11, col12 = st.columns(3)
        reassignments = col10.number_input("Reassignments", min_value=0, max_value=20, value=3)
        updates = col11.number_input("Updates", min_value=0, max_value=50, value=5)
        customer_type = col12.selectbox("Customer type", ["Internal", "External", "Executive", "Partner"])

        col13, col14, col15 = st.columns(3)
        affected_users = col13.number_input("Affected users", min_value=1, max_value=500, value=25)
        previous_incidents = col14.number_input("Previous service incidents", min_value=0, max_value=100, value=12)
        sla_target = col15.number_input("SLA target hours", min_value=1.0, max_value=168.0, value=8.0)

        submitted = st.form_submit_button("Predict risk")

    if submitted:
        incident = IncidentRequest(
            category=category,
            subcategory=subcategory,
            priority=priority,
            impact=impact,
            urgency=urgency,
            assignment_group=assignment_group,
            channel=channel,
            created_hour=created_hour,
            created_day_of_week=created_day,
            is_weekend=created_day in {"Saturday", "Sunday"},
            number_of_reassignments=reassignments,
            number_of_updates=updates,
            customer_type=customer_type,
            affected_users=affected_users,
            previous_incidents_for_service=previous_incidents,
            sla_target_hours=sla_target,
        )
        prediction = predict_sla_risk(incident)

        st.metric("SLA breach probability", f"{prediction.sla_breach_probability:.1%}")
        st.write(f"Risk level: **{prediction.risk_level}**")
        st.write(prediction.recommended_action)
        st.write("Reason codes")
        for reason in prediction.reason_codes:
            st.write(f"- {reason}")


def main() -> None:
    st.set_page_config(page_title="SLA Risk Analyzer", layout="wide")
    st.title("IT Incident Prediction & SLA Risk Analyzer")
    st.write(
        "An operations dashboard for spotting incidents that are likely to miss SLA targets "
        "before they become escalations."
    )

    if not settings.raw_data_path.exists():
        st.error("Incident dataset is missing. Run `python ml/src/data_generation.py` first.")
        return

    data = load_incidents()
    render_kpis(data)
    render_charts(data)
    render_prediction_form()


if __name__ == "__main__":
    main()

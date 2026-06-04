from enum import StrEnum
from typing import Final


class Category(StrEnum):
    APPLICATION = "Application"
    NETWORK = "Network"
    SECURITY = "Security"
    HARDWARE = "Hardware"
    DATABASE = "Database"
    SERVICE_REQUEST = "Service Request"


class Priority(StrEnum):
    CRITICAL = "Critical"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class Impact(StrEnum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class Urgency(StrEnum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class Channel(StrEnum):
    PORTAL = "Portal"
    EMAIL = "Email"
    PHONE = "Phone"
    MONITORING = "Monitoring"
    CHAT = "Chat"


class CustomerType(StrEnum):
    INTERNAL = "Internal"
    EXTERNAL = "External"
    EXECUTIVE = "Executive"
    PARTNER = "Partner"


class DayOfWeek(StrEnum):
    MONDAY = "Monday"
    TUESDAY = "Tuesday"
    WEDNESDAY = "Wednesday"
    THURSDAY = "Thursday"
    FRIDAY = "Friday"
    SATURDAY = "Saturday"
    SUNDAY = "Sunday"


class AssignmentGroup(StrEnum):
    APPLICATION_SUPPORT = "Application Support"
    NETWORK_OPERATIONS = "Network Operations"
    SECURITY_OPERATIONS = "Security Operations"
    WORKPLACE_SUPPORT = "Workplace Support"
    DATABASE_ADMINISTRATION = "Database Administration"
    SERVICE_DESK = "Service Desk"


class RiskLevel(StrEnum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


CATEGORY_SUBCATEGORIES: Final[dict[str, tuple[str, ...]]] = {
    Category.APPLICATION.value: (
        "Login issue",
        "Slow performance",
        "Data sync failure",
        "Workflow error",
    ),
    Category.NETWORK.value: ("VPN outage", "Packet loss", "Wi-Fi issue", "DNS failure"),
    Category.SECURITY.value: (
        "Access review",
        "Suspicious login",
        "Malware alert",
        "Phishing report",
    ),
    Category.HARDWARE.value: (
        "Laptop failure",
        "Peripheral issue",
        "Printer offline",
        "Disk warning",
    ),
    Category.DATABASE.value: (
        "Query timeout",
        "Backup failure",
        "Replication lag",
        "Connection pool",
    ),
    Category.SERVICE_REQUEST.value: (
        "Access request",
        "Software install",
        "Password reset",
        "New starter",
    ),
}

ASSIGNMENT_GROUP_BY_CATEGORY: Final[dict[str, str]] = {
    Category.APPLICATION.value: AssignmentGroup.APPLICATION_SUPPORT.value,
    Category.NETWORK.value: AssignmentGroup.NETWORK_OPERATIONS.value,
    Category.SECURITY.value: AssignmentGroup.SECURITY_OPERATIONS.value,
    Category.HARDWARE.value: AssignmentGroup.WORKPLACE_SUPPORT.value,
    Category.DATABASE.value: AssignmentGroup.DATABASE_ADMINISTRATION.value,
    Category.SERVICE_REQUEST.value: AssignmentGroup.SERVICE_DESK.value,
}

CATEGORY_OPTIONS: Final[tuple[str, ...]] = tuple(CATEGORY_SUBCATEGORIES)
PRIORITY_OPTIONS: Final[tuple[str, ...]] = tuple(priority.value for priority in Priority)
IMPACT_OPTIONS: Final[tuple[str, ...]] = tuple(impact.value for impact in Impact)
URGENCY_OPTIONS: Final[tuple[str, ...]] = tuple(urgency.value for urgency in Urgency)
CHANNEL_OPTIONS: Final[tuple[str, ...]] = tuple(channel.value for channel in Channel)
CUSTOMER_TYPE_OPTIONS: Final[tuple[str, ...]] = tuple(customer.value for customer in CustomerType)
DAY_OPTIONS: Final[tuple[str, ...]] = tuple(day.value for day in DayOfWeek)
ASSIGNMENT_GROUP_OPTIONS: Final[tuple[str, ...]] = tuple(group.value for group in AssignmentGroup)
WEEKEND_DAYS: Final[frozenset[str]] = frozenset({DayOfWeek.SATURDAY.value, DayOfWeek.SUNDAY.value})

LOW_RISK_THRESHOLD: Final[float] = 0.35
HIGH_RISK_THRESHOLD: Final[float] = 0.65

RISKY_CATEGORIES: Final[frozenset[str]] = frozenset(
    {Category.APPLICATION.value, Category.NETWORK.value, Category.SECURITY.value}
)

RECOMMENDATIONS: Final[dict[str, str]] = {
    RiskLevel.LOW.value: "Handle through normal support process.",
    RiskLevel.MEDIUM.value: "Prioritize ticket and review assignment group.",
    RiskLevel.HIGH.value: "Escalate to second-level support and monitor closely.",
}

SLA_TARGET_BY_PRIORITY: Final[dict[str, int]] = {
    Priority.CRITICAL.value: 4,
    Priority.HIGH.value: 8,
    Priority.MEDIUM.value: 24,
    Priority.LOW.value: 72,
}

SAMPLE_INCIDENT: Final[dict[str, object]] = {
    "category": Category.APPLICATION.value,
    "subcategory": "Login issue",
    "priority": Priority.HIGH.value,
    "impact": Impact.MEDIUM.value,
    "urgency": Urgency.HIGH.value,
    "assignment_group": AssignmentGroup.APPLICATION_SUPPORT.value,
    "channel": Channel.PORTAL.value,
    "created_hour": 9,
    "created_day_of_week": DayOfWeek.MONDAY.value,
    "is_weekend": False,
    "number_of_reassignments": 3,
    "number_of_updates": 5,
    "customer_type": CustomerType.INTERNAL.value,
    "affected_users": 25,
    "previous_incidents_for_service": 12,
    "sla_target_hours": 8,
}

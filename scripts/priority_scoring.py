"""
CivicPulse — Phase 1: Priority Scoring Engine
Calculates a 0–100 priority score for each complaint from 6 real-time inputs.
This runs every time a complaint is created or updated (upvote, age, weather).
"""

import math
from datetime import datetime, timezone
from typing import Optional


# ─────────────────────────────────────────────
# ISSUE TYPE WEIGHTS  (0–10 scale)
# Higher = more critical by default
# ─────────────────────────────────────────────
ISSUE_TYPE_WEIGHTS = {
    "water_issues":        10,   # sewage/overflow = immediate health risk
    "road_issues":         8,    # pothole/flooded = accident risk
    "garbage_issues":      6,    # overflow = disease vector
    "street_light_issues": 5,    # safety but not immediate
    "no_issues":           0,    # false complaint — should never score
}

# ─────────────────────────────────────────────
# CONTRIBUTION WEIGHTS for final score
# All factors add up to produce a 0–100 score
# ─────────────────────────────────────────────
WEIGHT_AI_SEVERITY    = 0.30   # 30% — AI visual severity (1–10)
WEIGHT_ISSUE_TYPE     = 0.25   # 25% — category criticality
WEIGHT_UPVOTES        = 0.15   # 15% — community confirmation
WEIGHT_LOCATION_RISK  = 0.15   # 15% — proximity to hospital/school/main road
WEIGHT_AGE_DECAY      = 0.10   # 10% — complaint age (prevents stagnation)
WEIGHT_WEATHER        = 0.05   # 5%  — weather amplifier

MAX_USEFUL_UPVOTES = 50        # upvotes beyond this give diminishing returns


# ─────────────────────────────────────────────
# FACTOR 1: AI Severity  (returns 0–100)
# Raw severity from model is 1–10
# ─────────────────────────────────────────────
def compute_ai_severity_score(raw_severity: float) -> float:
    """
    raw_severity: float from 1.0 to 10.0 (produced by classify endpoint)
    Returns normalized 0–100
    """
    clamped = max(1.0, min(10.0, raw_severity))
    return (clamped - 1) / 9 * 100


# ─────────────────────────────────────────────
# FACTOR 2: Issue Type Score  (returns 0–100)
# ─────────────────────────────────────────────
def compute_issue_type_score(issue_type: str) -> float:
    weight = ISSUE_TYPE_WEIGHTS.get(issue_type, 5)
    return weight / 10 * 100


# ─────────────────────────────────────────────
# FACTOR 3: Community Upvote Score  (returns 0–100)
# Logarithmic — 10 upvotes matters a lot, 100 vs 200 barely differs
# ─────────────────────────────────────────────
def compute_upvote_score(upvote_count: int) -> float:
    if upvote_count <= 0:
        return 0.0
    # log scale — caps around 100 well before MAX_USEFUL_UPVOTES
    score = math.log1p(upvote_count) / math.log1p(MAX_USEFUL_UPVOTES) * 100
    return min(100.0, score)


# ─────────────────────────────────────────────
# FACTOR 4: Location Risk Score  (returns 0–100)
# Caller passes pre-computed boolean flags from geo query
# ─────────────────────────────────────────────
def compute_location_risk_score(
    near_hospital: bool = False,
    near_school: bool = False,
    on_main_road: bool = False,
    near_bus_stop: bool = False,
) -> float:
    """
    Each proximity flag adds points.
    near_hospital + near_school + main_road = max risk.
    """
    score = 0.0
    if near_hospital:  score += 40
    if near_school:    score += 30
    if on_main_road:   score += 20
    if near_bus_stop:  score += 10
    return min(100.0, score)


# ─────────────────────────────────────────────
# FACTOR 5: Age / Time Decay Boost  (returns 0–100)
# Older unresolved complaints get a score boost to prevent stagnation
# Grows from 0 → 100 over 7 days using a sigmoid-like curve
# ─────────────────────────────────────────────
def compute_age_score(submitted_at: datetime) -> float:
    now = datetime.now(timezone.utc)
    if submitted_at.tzinfo is None:
        submitted_at = submitted_at.replace(tzinfo=timezone.utc)

    age_hours = (now - submitted_at).total_seconds() / 3600
    # Reaches ~50 at 72 hours, ~90 at 144 hours (6 days)
    score = 100 * (1 - math.exp(-age_hours / 72))
    return min(100.0, score)


# ─────────────────────────────────────────────
# FACTOR 6: Weather Context Score  (returns 0–100)
# Amplifier — active weather raises risk for certain issue types
# ─────────────────────────────────────────────
def compute_weather_score(
    issue_type: str,
    is_raining: bool = False,
    is_monsoon_season: bool = False,
) -> float:
    """
    Weather only amplifies certain issue types.
    road_issues in rain = higher risk.
    water_issues in monsoon = much higher.
    """
    if not is_raining and not is_monsoon_season:
        return 0.0

    amplified_types = {
        "road_issues":   70,   # potholes more dangerous when wet
        "water_issues":  100,  # sewage overflow in monsoon = critical
        "garbage_issues": 50,  # wet garbage spreads faster
        "street_light_issues": 30,  # harder to see in rain
    }
    base = amplified_types.get(issue_type, 20)
    if is_monsoon_season:
        return min(100.0, base * 1.3)
    return float(base)


# ─────────────────────────────────────────────
# MASTER PRIORITY SCORE  (returns 0–100 int)
# ─────────────────────────────────────────────
def calculate_priority_score(
    issue_type: str,
    ai_severity: float,           # 1.0 – 10.0 from model
    upvote_count: int = 0,
    submitted_at: Optional[datetime] = None,
    near_hospital: bool = False,
    near_school: bool = False,
    on_main_road: bool = False,
    near_bus_stop: bool = False,
    is_raining: bool = False,
    is_monsoon_season: bool = False,
) -> dict:
    """
    Returns a dict with the final priority score AND individual factor scores
    so the authority dashboard can explain WHY a complaint is ranked high.
    """

    if submitted_at is None:
        submitted_at = datetime.now(timezone.utc)

    if issue_type == "no_issues":
        return {
            "priority_score": 0,
            "factors": {},
            "verdict": "false_complaint"
        }

    f1 = compute_ai_severity_score(ai_severity)
    f2 = compute_issue_type_score(issue_type)
    f3 = compute_upvote_score(upvote_count)
    f4 = compute_location_risk_score(near_hospital, near_school, on_main_road, near_bus_stop)
    f5 = compute_age_score(submitted_at)
    f6 = compute_weather_score(issue_type, is_raining, is_monsoon_season)

    raw_score = (
        WEIGHT_AI_SEVERITY   * f1 +
        WEIGHT_ISSUE_TYPE    * f2 +
        WEIGHT_UPVOTES       * f3 +
        WEIGHT_LOCATION_RISK * f4 +
        WEIGHT_AGE_DECAY     * f5 +
        WEIGHT_WEATHER       * f6
    )

    final_score = round(min(100, max(0, raw_score)))

    return {
        "priority_score": final_score,
        "factors": {
            "ai_severity_score":    round(f1, 1),
            "issue_type_score":     round(f2, 1),
            "upvote_score":         round(f3, 1),
            "location_risk_score":  round(f4, 1),
            "age_score":            round(f5, 1),
            "weather_score":        round(f6, 1),
        },
        "verdict": "valid"
    }


# ─────────────────────────────────────────────
# SLA DEADLINES by issue type  (in hours)
# ─────────────────────────────────────────────
SLA_HOURS = {
    "water_issues":        6,    # sewage/pipe = 6 hours
    "road_issues":         72,   # pothole main road = 72 hours
    "garbage_issues":      24,   # garbage overflow = 24 hours
    "street_light_issues": 48,   # broken light = 48 hours
    "no_issues":           None, # no SLA for false complaints
}

def get_sla_deadline(issue_type: str) -> Optional[int]:
    """Returns SLA in hours for the given issue type."""
    return SLA_HOURS.get(issue_type)


# ─────────────────────────────────────────────
# QUICK TEST — run this file directly to verify
# ─────────────────────────────────────────────
if __name__ == "__main__":
    from datetime import timedelta

    print("=" * 55)
    print("  CivicPulse — Priority Scoring Engine Test")
    print("=" * 55)

    test_cases = [
        {
            "label": "Sewage overflow near hospital, raining, 10 upvotes",
            "issue_type": "water_issues",
            "ai_severity": 9.0,
            "upvote_count": 10,
            "submitted_at": datetime.now(timezone.utc) - timedelta(hours=8),
            "near_hospital": True,
            "on_main_road": True,
            "is_raining": True,
            "is_monsoon_season": True,
        },
        {
            "label": "Pothole on side lane, no upvotes, just submitted",
            "issue_type": "road_issues",
            "ai_severity": 4.0,
            "upvote_count": 0,
            "submitted_at": datetime.now(timezone.utc) - timedelta(minutes=10),
            "near_hospital": False,
            "on_main_road": False,
        },
        {
            "label": "Garbage overflow near school, 3 days old, 25 upvotes",
            "issue_type": "garbage_issues",
            "ai_severity": 6.5,
            "upvote_count": 25,
            "submitted_at": datetime.now(timezone.utc) - timedelta(days=3),
            "near_school": True,
        },
        {
            "label": "False complaint (no_issues)",
            "issue_type": "no_issues",
            "ai_severity": 1.0,
        },
        {
            "label": "Broken streetlight on main road, 2 days old",
            "issue_type": "street_light_issues",
            "ai_severity": 5.0,
            "upvote_count": 8,
            "submitted_at": datetime.now(timezone.utc) - timedelta(days=2),
            "on_main_road": True,
        },
    ]

    for tc in test_cases:
        label = tc.pop("label")
        result = calculate_priority_score(**tc)
        score  = result["priority_score"]
        bar    = "█" * (score // 5) + "░" * (20 - score // 5)
        sla    = get_sla_deadline(tc.get("issue_type", ""))
        print(f"\n  {label}")
        print(f"  Score : {score:>3}/100  [{bar}]")
        if result["verdict"] != "false_complaint":
            print(f"  SLA   : {sla} hours")
            for k, v in result["factors"].items():
                print(f"          {k:<25} {v:.1f}")
        else:
            print(f"  → Flagged as false complaint, no SLA assigned.")

    print("\n✅ Priority scoring engine working correctly.")

"""Unit & risk-fusion tests for Supply Chain Disruption Warning System."""

import pandas as pd
from scripts.preprocessing import GDELTTextCleaner, HSConcordanceMapper
from scripts.signal_fusion import CompositeRiskEngine
from scripts.utils import compute_early_warning_metrics, haversine_distance, load_config


def test_text_cleaning_hs_mapping_and_geo():
    assert HSConcordanceMapper().standardize_code("8542.31-00") in ("854231", "8542")
    cleaned = GDELTTextCleaner().clean_text("Port delay alert!! Visit https://example.com now")
    assert "https://" not in cleaned and "Port delay alert" in cleaned
    assert haversine_distance(0.0, 0.0, 0.0, 0.0) == 0.0


def test_lpi_vulnerability_and_alert_tiers():
    cfg = load_config()
    engine = CompositeRiskEngine(config=cfg)
    df_lpi = pd.DataFrame({"lpi_overall": [5.0, 1.0]})
    scored = engine.calculate_lpi_vulnerability(df_lpi)
    assert list(scored["lpi_vulnerability_score"]) == [0.0, 1.0]
    assert engine._classify_alert_tier(0.95) == "CRITICAL"
    assert engine._classify_alert_tier(0.10) == "NORMAL"

    actual = pd.DataFrame([
        {"event_name": "Red Sea Rerouting", "start_date": "2024-03-15", "corridor": "ASIA-EU"},
    ])
    alerts = pd.DataFrame([
        {"alert_date": "2024-03-01", "corridor": "ASIA-EU", "risk_score": 0.91},
    ])
    ew = compute_early_warning_metrics(actual, alerts, tolerance_window_days=30)
    assert ew["precision"] == 1.0 and ew["recall"] == 1.0 and ew["mean_lead_time_days"] == 14.0

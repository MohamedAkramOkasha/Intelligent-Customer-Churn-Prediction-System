import numpy as np
import pandas as pd
import pytest

from churn import config
from churn.calibration import calibration_report, calibration_table, wilson_interval
from churn.economics import (
    CampaignAssumptions,
    best_profit_threshold,
    customer_value,
    expected_campaign_value,
    net_profit,
    profit_curve,
)

# --------------------------------------------------------------------------- #
# Economics / profit threshold
# --------------------------------------------------------------------------- #
Y = np.array([1, 1, 0, 0, 1, 0])
P = np.array([0.9, 0.7, 0.6, 0.3, 0.2, 0.1])
MONTHLY = np.full(6, 100.0)
# Revenue-only model (the old behaviour): full margin, no discount.
REVENUE_ONLY = CampaignAssumptions(cost_per_contact=40, save_rate=0.25, margin=1.0,
                                   discount_pct=0.0, discount_months=0, offer_uptake=0.0,
                                   horizon_months=12)
REALISTIC = CampaignAssumptions(cost_per_contact=40, save_rate=0.25, margin=0.5,
                                discount_pct=0.15, discount_months=3, offer_uptake=0.5,
                                horizon_months=12)


def test_customer_value_is_monthly_times_horizon():
    assert customer_value([10.0])[0] == 10.0 * config.REVENUE_HORIZON_MONTHS


def test_net_profit_by_hand_revenue_only():
    # threshold 0.65 -> contacts customers 0 and 1, both churners worth 1,200 each
    r = net_profit(Y, P, MONTHLY, 0.65, REVENUE_ONLY)
    assert r["contacted"] == 2 and r["churners_reached"] == 2
    assert r["margin_saved"] == pytest.approx(0.25 * 2400)
    assert r["discount_cost"] == 0
    assert r["net_profit"] == pytest.approx(600 - 80)


def test_net_profit_by_hand_with_margin_and_discounts():
    # threshold 0.5 -> contacts customers 0, 1 (churners) and 2 (non-churner)
    # discount per customer = 0.15 * 100 * 3 = 45; margin per save = 0.5 * 100 * 12 = 600
    r = net_profit(Y, P, MONTHLY, 0.5, REALISTIC)
    assert r["contacted"] == 3
    assert r["margin_saved"] == pytest.approx(0.25 * 600 * 2)                 # 300
    assert r["discount_cost"] == pytest.approx(0.25 * 45 * 2 + 0.5 * 45)      # 22.5 + 22.5
    assert r["contact_cost"] == pytest.approx(120)
    assert r["net_profit"] == pytest.approx(300 - 45 - 120)


def test_expected_value_matches_realised_when_probabilities_are_outcomes():
    realised = net_profit(Y, Y.astype(float), MONTHLY, 0.0, REALISTIC)
    expected = expected_campaign_value(Y.astype(float), MONTHLY, REALISTIC)
    assert expected["net_profit"] == pytest.approx(realised["net_profit"])


def test_margin_and_discounts_raise_the_threshold():
    loose = best_profit_threshold(Y, P, MONTHLY, REVENUE_ONLY)
    strict = best_profit_threshold(Y, P, MONTHLY, REALISTIC)
    assert strict > loose


def test_best_threshold_stops_before_unprofitable_contacts():
    # Revenue-only: customer 4 (p=0.2) is a churner worth 0.25*1200=300 > 40 but needs
    # contacting 2 non-churners first (+300-120>0), so reaching them still pays.
    grid = np.array([0.15, 0.25, 0.5, 0.65, 0.8, 0.95])
    t = best_profit_threshold(Y, P, MONTHLY, REVENUE_ONLY, grid=grid)
    profits = {g: net_profit(Y, P, MONTHLY, g, REVENUE_ONLY)["net_profit"] for g in grid}
    assert profits[t] == max(profits.values())
    assert t == 0.15


def test_expensive_contacts_raise_the_threshold():
    cheap = best_profit_threshold(Y, P, MONTHLY, CampaignAssumptions(cost_per_contact=1))
    pricey = best_profit_threshold(Y, P, MONTHLY, CampaignAssumptions(cost_per_contact=120))
    assert pricey > cheap


def test_profit_curve_length_matches_grid():
    assert len(profit_curve(Y, P, MONTHLY, grid=np.array([0.1, 0.5]))) == 2


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def test_wilson_interval_contains_rate_and_narrows_with_n():
    lo_small, hi_small = wilson_interval(5, 20)
    lo_big, hi_big = wilson_interval(250, 1000)
    assert lo_small < 0.25 < hi_small and lo_big < 0.25 < hi_big
    assert (hi_big - lo_big) < (hi_small - lo_small)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def _scored(n, prob, churners, group="A", split="test"):
    return pd.DataFrame({"churn_probability": [prob] * n, "actual_churn": [1] * churners + [0] * (n - churners),
                         "risk_tier": group, "segment": group, "split": split})


def test_flags_large_gap_and_small_sample():
    big_gap = _scored(400, 0.60, 120, group="Off")        # predicts 60%, actual 30%
    fine = _scored(400, 0.30, 120, group="Good")          # predicts 30%, actual 30%
    tiny = _scored(20, 0.30, 6, group="Tiny")
    table = calibration_table(pd.concat([big_gap, fine, tiny]), "segment").set_index("group")
    assert table.loc["Off", "flag"] == "large gap"
    assert table.loc["Good", "flag"] == "ok"
    assert "small sample" in table.loc["Tiny", "flag"]
    assert table.loc["Off", "gap"] == pytest.approx(0.30)


def test_report_uses_test_split_only():
    df = pd.concat([_scored(200, 0.3, 60, "Low", "test"), _scored(5000, 0.9, 0, "Low", "train")])
    report = calibration_report(df)
    assert set(report["n"]) == {200}
    assert set(report["group_type"]) == {"risk_tier", "segment"}

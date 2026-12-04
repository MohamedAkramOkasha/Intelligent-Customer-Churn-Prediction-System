"""Retention-campaign economics and the profit-maximising decision threshold.

Campaign model (identical in training, the Retention planner and the threshold page)
-----------------------------------------------------------------------------------
Everyone at or above the threshold is contacted at ``cost_per_contact`` and offered a
retention discount of ``discount_pct`` of their monthly bill for ``discount_months``.

* **Churner, saved** (probability ``save_rate``): we keep ``margin x MonthlyCharges x
  horizon`` of contribution margin, minus the discount they were given.
* **Churner, not saved**: leaves anyway; only the contact cost is spent.
* **Non-churner**: would have stayed anyway. A share ``offer_uptake`` of them accept the
  discount, which is pure loss.

Discounts are charged at full revenue, not at margin: a price cut on revenue that would
have been collected anyway drops straight to profit, because the cost of serving the
customer does not change. So for a threshold ``t`` on customers with known outcomes ``y``::

    net_profit(t) = sum over contacted i of
        y_i     * save_rate    * (margin * m_i * horizon - discount_i)
      - (1-y_i) * offer_uptake * discount_i
      - cost_per_contact

    with m_i = MonthlyCharges_i and discount_i = discount_pct * m_i * discount_months.

``expected_campaign_value`` is the same formula with ``y_i`` replaced by the predicted
churn probability, for planning a campaign on customers whose outcome is still unknown.

Run ``python -m churn.economics`` to recompute the profit threshold and its test-set
comparison in ``models/model_metadata.json`` after changing the default assumptions,
without retraining the model.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from churn import config

THRESHOLD_GRID = np.round(np.arange(0.02, 0.981, 0.01), 2)


@dataclass(frozen=True)
class CampaignAssumptions:
    """Business inputs of a retention campaign. Defaults live in ``config``."""

    cost_per_contact: float = config.DEFAULT_COST_PER_CUSTOMER
    save_rate: float = config.DEFAULT_SAVE_RATE
    margin: float = config.DEFAULT_CONTRIBUTION_MARGIN
    discount_pct: float = config.DEFAULT_DISCOUNT_PCT
    discount_months: int = config.DEFAULT_DISCOUNT_MONTHS
    offer_uptake: float = config.DEFAULT_OFFER_UPTAKE
    horizon_months: int = config.REVENUE_HORIZON_MONTHS


DEFAULT_ASSUMPTIONS = CampaignAssumptions()


def customer_value(
    monthly_charges: np.ndarray, horizon_months: int = config.REVENUE_HORIZON_MONTHS
) -> np.ndarray:
    """Revenue preserved by retaining a customer over the planning horizon."""
    return np.asarray(monthly_charges, dtype=float) * horizon_months


def _per_customer(
    monthly_charges: np.ndarray, a: CampaignAssumptions
) -> tuple[np.ndarray, np.ndarray]:
    """(margin kept if a churner is saved, net of the discount; discount cost per customer)."""
    monthly = np.asarray(monthly_charges, dtype=float)
    discount = a.discount_pct * monthly * a.discount_months
    saved_value = a.margin * monthly * a.horizon_months - discount
    return saved_value, discount


def _campaign(
    churn: np.ndarray, monthly_charges: np.ndarray, a: CampaignAssumptions
) -> dict[str, float]:
    """Campaign outcome for the contacted customers; ``churn`` may be 0/1 or a probability."""
    churn = np.asarray(churn, dtype=float)
    saved_value, discount = _per_customer(monthly_charges, a)
    contacted = len(churn)
    margin_saved = float(a.save_rate * (churn * (saved_value + discount)).sum())
    discount_cost = float(
        (churn * a.save_rate * discount).sum() + ((1 - churn) * a.offer_uptake * discount).sum()
    )
    contact_cost = float(a.cost_per_contact * contacted)
    return {
        "contacted": contacted,
        "margin_saved": margin_saved,
        "discount_cost": discount_cost,
        "contact_cost": contact_cost,
        "cost": discount_cost + contact_cost,
        "net_profit": margin_saved - discount_cost - contact_cost,
    }


def net_profit(
    y_true: np.ndarray,
    proba: np.ndarray,
    monthly_charges: np.ndarray,
    threshold: float,
    assumptions: CampaignAssumptions = DEFAULT_ASSUMPTIONS,
) -> dict[str, float]:
    """Realised campaign outcome if everyone with ``proba >= threshold`` is contacted.

    ``margin_saved`` is the gross margin kept from saved churners before discounts;
    ``cost`` is discounts plus contact costs; ``net_profit`` is the difference.
    """
    y_true, proba, monthly = (np.asarray(x, dtype=float) for x in (y_true, proba, monthly_charges))
    flagged = proba >= threshold
    result = _campaign(y_true[flagged], monthly[flagged], assumptions)
    return {
        "threshold": float(threshold),
        "churners_reached": int(y_true[flagged].sum()),
        **result,
    }


def expected_campaign_value(
    proba: np.ndarray,
    monthly_charges: np.ndarray,
    assumptions: CampaignAssumptions = DEFAULT_ASSUMPTIONS,
) -> dict[str, float]:
    """Expected outcome of contacting every given customer, using predicted probabilities."""
    return _campaign(proba, monthly_charges, assumptions)


def profit_curve(
    y_true: np.ndarray,
    proba: np.ndarray,
    monthly_charges: np.ndarray,
    assumptions: CampaignAssumptions = DEFAULT_ASSUMPTIONS,
    grid: np.ndarray = THRESHOLD_GRID,
) -> list[dict[str, float]]:
    """``net_profit`` evaluated over a grid of thresholds."""
    return [net_profit(y_true, proba, monthly_charges, t, assumptions) for t in grid]


def best_profit_threshold(
    y_true: np.ndarray,
    proba: np.ndarray,
    monthly_charges: np.ndarray,
    assumptions: CampaignAssumptions = DEFAULT_ASSUMPTIONS,
    grid: np.ndarray = THRESHOLD_GRID,
) -> float:
    """Threshold on ``grid`` with the highest net profit (ties -> the higher threshold,
    i.e. the smaller, cheaper campaign)."""
    curve = profit_curve(y_true, proba, monthly_charges, assumptions, grid)
    profits = np.array([c["net_profit"] for c in curve])
    best = np.flatnonzero(profits == profits.max())[-1]
    return float(grid[best])


def threshold_report(
    oof: pd.DataFrame,
    test: pd.DataFrame,
    f1_threshold: float,
    assumptions: CampaignAssumptions = DEFAULT_ASSUMPTIONS,
) -> dict:
    """Profit threshold chosen on out-of-fold predictions, compared with F1 on the test set.

    ``oof`` needs ``oof_probability``, ``actual_churn`` and ``MonthlyCharges``; ``test``
    needs ``churn_probability``, ``actual_churn`` and ``MonthlyCharges``.
    """
    profit_t = best_profit_threshold(
        oof["actual_churn"], oof["oof_probability"], oof["MonthlyCharges"], assumptions
    )
    y, p, m = test["actual_churn"], test["churn_probability"], test["MonthlyCharges"]
    comparison = {
        name: {k: round(v, 2) for k, v in net_profit(y, p, m, t, assumptions).items()}
        for name, t in (("f1", f1_threshold), ("profit", profit_t))
    }
    return {
        "profit_threshold": profit_t,
        "profit_assumptions": asdict(assumptions),
        "test_campaign_by_threshold": comparison,
    }


def main() -> None:
    """Refresh the profit-threshold fields of the model metadata from saved predictions."""
    metadata = json.loads(config.METADATA_PATH.read_text())
    oof = pd.read_csv(config.OOF_PATH)
    scored = pd.read_csv(config.SCORED_PATH)
    report = threshold_report(oof, scored[scored["split"] == "test"],
                              float(metadata["decision_threshold"]))
    metadata.update(report)
    config.METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""STEP 6 - Budget-aware retention optimizer.

For each at-risk customer and each possible offer:
    expected saving = (P_churn_before - P_churn_after) x customer value - offer cost
Pick the best offer per customer, then fill the budget greedily by return on cost.
Run:  python -m src.optimizer   (also produces the "money saved" comparison for the paper)
"""
import numpy as np
import pandas as pd

from src.explain import counterfactuals
from src.preprocess import get_splits


def plan_retention(cg, df, budget, value_months=12, max_candidates=500):
    scored = cg.score(df).reset_index(drop=True)
    scored["customer_value"] = scored["MonthlyCharges"] * value_months
    cand = scored[scored["churn_prob"] >= cg.threshold * 0.8] \
        .sort_values("churn_prob", ascending=False).head(max_candidates)
    if cand.empty:
        return pd.DataFrame(), {"selected": 0, "spent": 0.0, "expected_saving": 0.0}
    cf = counterfactuals(cg, cand.reset_index(drop=True))
    cf["customer_value"] = cand["customer_value"].values[cf["row"]]
    cf["expected_saving"] = cf["risk_reduction"] * cf["customer_value"] - cf["cost"]
    best = cf.sort_values("expected_saving", ascending=False).drop_duplicates("row")
    best = best[best["expected_saving"] > 0].copy()
    best["roi"] = best["expected_saving"] / best["cost"]
    best = best.sort_values("roi", ascending=False)
    best["cumulative_cost"] = best["cost"].cumsum()
    chosen = best[best["cumulative_cost"] <= budget]
    info = cand.reset_index(drop=True).iloc[chosen["row"]]
    plan = pd.DataFrame({
        "customerID": info["customerID"].values,
        "segment": info["segment"].values,
        "churn_prob": chosen["prob_before"].round(3).values,
        "likely_churn_window": info["likely_churn_window"].values,
        "recommended_action": chosen["action"].values,
        "prob_after_action": chosen["prob_after"].round(3).values,
        "offer_cost": chosen["cost"].round(2).values,
        "customer_value": chosen["customer_value"].round(2).values,
        "expected_saving": chosen["expected_saving"].round(2).values,
    })
    summary = {"selected": len(plan), "spent": float(plan["offer_cost"].sum()),
               "expected_saving": float(plan["expected_saving"].sum())}
    return plan, summary


def campaign_profit(y, value, rank_score, budget, offer_cost=50.0, success=0.3):
    """Business metric on the TEST set using the TRUE churn labels:
    contact the top-K customers by rank_score (K = budget / offer cost);
    each real churner we contact is saved with probability `success`."""
    k = int(budget // offer_cost)
    top = np.argsort(-rank_score)[:k]
    return float((y[top] * value[top]).sum() * success - k * offer_cost)


def main():
    from src.predict import ChurnGuard
    cg = ChurnGuard()
    _, _, test = get_splits()
    y = test["churn"].values
    value = (test["MonthlyCharges"] * 12).values
    base = pd.read_csv("results/test_scores_baselines.csv")
    p_cg = cg.churn_prob(test)
    rng = np.random.default_rng(0)
    rows = []
    for budget in [2000, 5000, 10000]:
        r = {"Budget ($)": budget,
             "Random targeting": np.mean([campaign_profit(y, value, rng.random(len(y)), budget) for _ in range(50)]),
             "Risk-only (XGBoost)": campaign_profit(y, value, base["XGBoost"].values, budget),
             "Risk-only (ChurnGuard-Net)": campaign_profit(y, value, p_cg, budget),
             "Value-aware (ChurnGuard AI)": campaign_profit(y, value, p_cg * value, budget)}
        rows.append(r)
    table = pd.DataFrame(rows).round(0)
    table.to_csv("results/campaign_profit.csv", index=False)
    print("Net campaign profit on test set (offer cost $50, 30% success):")
    print(table.to_string(index=False))

    plan, s = plan_retention(cg, test, budget=5000)
    print(f"\nPersonalised plan with $5000: {s['selected']} customers, spent ${s['spent']:.0f}, "
          f"expected saving ${s['expected_saving']:.0f}")
    print(plan.head(8).to_string(index=False))
    plan.to_csv("results/sample_retention_plan.csv", index=False)


if __name__ == "__main__":
    main()

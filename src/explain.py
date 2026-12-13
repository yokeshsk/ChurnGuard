"""STEP 5 - Explainability: WHY a customer may leave (SHAP) and
WHAT change would keep them (counterfactual what-if actions).
Run:  python -m src.explain     (saves global feature importance)
"""
import os
import numpy as np
import pandas as pd
import shap

from src.preprocess import CAT_COLS, FEATURES, NUM_COLS, get_splits

# Actionable changes a company can actually offer. Costs are yearly, in dollars
# (assumptions - change them to match the business).
ACTIONS = [
    {"name": "Offer 1-year contract (10% off)", "feature": "Contract",
     "applies": lambda d: d["Contract"] == "Month-to-month",
     "change": lambda d: d.assign(Contract="One year"),
     "cost": lambda d: 0.10 * d["MonthlyCharges"] * 12},
    {"name": "Free tech support for 6 months", "feature": "TechSupport",
     "applies": lambda d: d["TechSupport"] == "No",
     "change": lambda d: d.assign(TechSupport="Yes"),
     "cost": lambda d: pd.Series(60.0, index=d.index)},
    {"name": "Free online security for 6 months", "feature": "OnlineSecurity",
     "applies": lambda d: d["OnlineSecurity"] == "No",
     "change": lambda d: d.assign(OnlineSecurity="Yes"),
     "cost": lambda d: pd.Series(48.0, index=d.index)},
    {"name": "Move to automatic card payment", "feature": "PaymentMethod",
     "applies": lambda d: d["PaymentMethod"] == "Electronic check",
     "change": lambda d: d.assign(PaymentMethod="Credit card (automatic)"),
     "cost": lambda d: pd.Series(15.0, index=d.index)},
    {"name": "15% discount on monthly bill", "feature": "MonthlyCharges",
     "applies": lambda d: d["MonthlyCharges"] > 0,
     "change": lambda d: d.assign(MonthlyCharges=d["MonthlyCharges"] * 0.85),
     "cost": lambda d: 0.15 * d["MonthlyCharges"] * 12},
]


def counterfactuals(cg, df_clean):
    """For every customer and every applicable action: new churn probability.
    Returns long table: index, action, feature, prob_before, prob_after, cost."""
    before = cg.churn_prob(df_clean)
    rows = []
    for a in ACTIONS:
        ok = a["applies"](df_clean).values
        if not ok.any():
            continue
        sub = df_clean[ok]
        after = cg.churn_prob(a["change"](sub))
        rows.append(pd.DataFrame({"row": np.where(ok)[0], "action": a["name"], "feature": a["feature"],
                                  "prob_before": before[ok], "prob_after": after,
                                  "cost": a["cost"](sub).values}))
    out = pd.concat(rows, ignore_index=True)
    out["risk_reduction"] = out["prob_before"] - out["prob_after"]
    return out


def make_explainer(cg, background_df, n_background=50):
    bg = cg.pp.flat(background_df.sample(min(n_background, len(background_df)), random_state=0))
    return shap.explainers.Permutation(cg.predict_flat, shap.maskers.Independent(bg), feature_names=FEATURES)


def explain_customer(cg, explainer, row_clean, top=5):
    """Top reasons for ONE customer. Positive impact = pushes risk up."""
    sv = explainer(cg.pp.flat(row_clean), max_evals=400, silent=True)
    vals = sv.values[0]
    out = pd.DataFrame({"feature": FEATURES,
                        "value": [str(row_clean.iloc[0][f]) for f in FEATURES],
                        "impact": vals})
    out = out.reindex(out["impact"].abs().sort_values(ascending=False).index).head(top)
    out["effect"] = np.where(out["impact"] > 0, "raises risk", "lowers risk")
    return out.reset_index(drop=True)


def main():
    from src.predict import ChurnGuard
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cg = ChurnGuard()
    train, _, test = get_splits()
    explainer = make_explainer(cg, train)
    sample = test.sample(80, random_state=1)   # ~1 minute on a laptop
    sv = explainer(cg.pp.flat(sample), max_evals=400, silent=True)
    imp = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(sv.values).mean(0)}) \
        .sort_values("mean_abs_shap", ascending=False)
    os.makedirs("results", exist_ok=True)
    imp.to_csv("results/global_importance.csv", index=False)
    plt.figure(figsize=(7, 5))
    plt.barh(imp["feature"][::-1], imp["mean_abs_shap"][::-1], color="#2f6f73")
    plt.xlabel("Mean |SHAP value| (impact on churn probability)")
    plt.title("ChurnGuard-Net: global churn drivers")
    plt.tight_layout(); plt.savefig("results/global_importance.png", dpi=150)
    print(imp.head(8).to_string(index=False))

    # demo for one high-risk customer
    scored = cg.score(test)
    i = int(scored["churn_prob"].idxmax())
    row = test.iloc[[i]]
    print(f"\nCustomer {row['customerID'].iloc[0]}: risk {scored['churn_prob'].iloc[i]:.2f}, "
          f"churn {scored['likely_churn_window'].iloc[i]}")
    print(explain_customer(cg, explainer, row).to_string(index=False))
    print(counterfactuals(cg, row)[["action", "prob_before", "prob_after", "cost"]].round(3).to_string(index=False))
    print("Saved results/global_importance.csv and .png")


if __name__ == "__main__":
    main()

"""STEP 7 - ChurnGuard AI dashboard (Streamlit + SQLite).
Run:  streamlit run app.py
"""
import os
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from src.explain import ACTIONS, counterfactuals, explain_customer, make_explainer
from src.optimizer import plan_retention
from src.predict import ChurnGuard
from src.preprocess import REQUIRED_COLS, clean, get_splits

DB = "churnguard.db"
st.set_page_config(page_title="ChurnGuard AI", page_icon="🛡️", layout="wide")


# ---------- loading (cached so it happens only once) ----------
@st.cache_resource
def load_model():
    return ChurnGuard()


@st.cache_resource
def load_explainer(_cg):
    train, _, _ = get_splits()
    return make_explainer(_cg, train)


# ---------- database ----------
def db():
    return sqlite3.connect(DB)


def save_batch(scored, source):
    batch = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cols = ["customerID", "tenure", "MonthlyCharges", "Contract", "churn_prob", "risk_level",
            "likely_churn_window", "segment", "annual_value"]
    out = scored[cols].copy()
    out["batch"] = batch
    with db() as con:
        out.to_sql("predictions", con, if_exists="append", index=False)
        pd.DataFrame([{"batch": batch, "source": source, "customers": len(out),
                       "avg_risk": float(out["churn_prob"].mean())}]) \
            .to_sql("batches", con, if_exists="append", index=False)
    return batch


def save_plan(plan, budget):
    p = plan.copy()
    p["budget"] = budget
    p["created"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with db() as con:
        p.to_sql("retention_plans", con, if_exists="append", index=False)


def read_sql(q):
    if not os.path.exists(DB):
        return pd.DataFrame()
    with db() as con:
        try:
            return pd.read_sql(q, con)
        except Exception:
            return pd.DataFrame()


# ---------- app ----------
if not os.path.exists("artifacts/model.pt"):
    st.error("No trained model found. Run `python -m src.train` first, then reload this page.")
    st.stop()

cg = load_model()
st.sidebar.title("🛡️ ChurnGuard AI")
st.sidebar.caption("Will they churn, when, why, and what keeps them?")
page = st.sidebar.radio("Go to", ["Upload & predict", "Overview", "Customer view",
                                  "Retention plan", "Model comparison", "History"])

if "raw" not in st.session_state:
    st.session_state.raw = None

# ----- Upload -----
if page == "Upload & predict":
    st.header("Upload customers and predict churn")
    st.write("Upload a CSV in the IBM Telco format. A `Churn` column is optional.")
    file = st.file_uploader("Customer CSV", type="csv")
    c1, c2 = st.columns(2)
    if c1.button("Use demo data (1,409 test customers)"):
        _, _, test = get_splits()
        st.session_state.raw, source = test.drop(columns=["Churn", "churn"]), "demo test set"
        st.session_state.source = source
    if file is not None:
        df = pd.read_csv(file)
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            st.error(f"These columns are missing from the file: {missing}")
        else:
            st.session_state.raw, st.session_state.source = df, file.name
    if st.session_state.raw is not None:
        scored = cg.score(st.session_state.raw)
        st.session_state.scored = scored
        if c2.button("Save predictions to database"):
            b = save_batch(scored, st.session_state.get("source", "upload"))
            st.success(f"Saved {len(scored)} predictions (batch {b}).")
        st.dataframe(scored[["customerID", "tenure", "Contract", "MonthlyCharges", "churn_prob",
                             "risk_level", "likely_churn_window", "segment"]]
                     .sort_values("churn_prob", ascending=False), width="stretch")

elif "scored" not in st.session_state and page in ["Overview", "Customer view", "Retention plan"]:
    st.info("Load customers first on the **Upload & predict** page.")

# ----- Overview -----
elif page == "Overview":
    s = st.session_state.scored
    st.header("Customer base overview")
    high = (s["churn_prob"] >= cg.threshold).sum()
    c = st.columns(4)
    c[0].metric("Customers", f"{len(s):,}")
    c[1].metric("Predicted to churn", f"{high:,}", f"{high / len(s):.1%} of base", delta_color="off")
    c[2].metric("Average churn risk", f"{s['churn_prob'].mean():.1%}")
    c[3].metric("Yearly revenue at risk", f"${(s['churn_prob'] * s['annual_value']).sum():,.0f}")
    l, r = st.columns(2)
    l.subheader("Risk distribution")
    counts, edges = np.histogram(s["churn_prob"], bins=10, range=(0, 1))
    l.bar_chart(pd.DataFrame({"customers": counts}, index=[f"{e:.1f}" for e in edges[:-1]]))
    r.subheader("Customers per segment")
    r.bar_chart(s["segment"].value_counts())
    l.subheader("Average risk by contract")
    l.bar_chart(s.groupby("Contract")["churn_prob"].mean())
    r.subheader("When high-risk customers may leave")
    hr = s[s["churn_prob"] >= cg.threshold]
    r.bar_chart(pd.cut(hr["months_left_est"], [0, 3, 6, 12, 24, 100],
                       labels=["0-3 mo", "3-6 mo", "6-12 mo", "1-2 yr", "2 yr+"]).value_counts().sort_index())

# ----- Customer view -----
elif page == "Customer view":
    s = st.session_state.scored
    st.header("Single customer: why, when and what to do")
    ids = s.sort_values("churn_prob", ascending=False)["customerID"].tolist()
    cid = st.selectbox("Customer (sorted by risk)", ids)
    row = s[s["customerID"] == cid].iloc[[0]]
    raw_row = clean(row)
    c = st.columns(4)
    c[0].metric("Churn risk", f"{row['churn_prob'].iloc[0]:.1%}", row["risk_level"].iloc[0], delta_color="off")
    c[1].metric("Likely to leave", row["likely_churn_window"].iloc[0])
    c[2].metric("Tenure", f"{row['tenure'].iloc[0]} months")
    c[3].metric("Yearly value", f"${row['annual_value'].iloc[0]:,.0f}")
    st.caption(row["segment"].iloc[0])

    l, r = st.columns(2)
    with l:
        st.subheader("Why: top reasons (SHAP)")
        with st.spinner("Explaining ..."):
            reasons = explain_customer(cg, load_explainer(cg), raw_row)
        st.bar_chart(reasons.set_index("feature")["impact"])
        st.dataframe(reasons.round(4), width="stretch", hide_index=True)
    with r:
        st.subheader("What would keep them (counterfactuals)")
        cf = counterfactuals(cg, raw_row.reset_index(drop=True))
        top_feats = set(reasons.loc[reasons["impact"] > 0, "feature"])
        cf["fixes a top reason"] = cf["feature"].isin(top_feats)
        cf["expected saving ($)"] = cf["risk_reduction"] * row["annual_value"].iloc[0] - cf["cost"]
        st.dataframe(cf[["action", "prob_after", "risk_reduction", "cost", "expected saving ($)",
                         "fixes a top reason"]].sort_values("expected saving ($)", ascending=False).round(3),
                     width="stretch", hide_index=True)

    st.subheader("Try your own what-if")
    w = st.columns(4)
    opts = lambda col: cg.pp.cats[col]
    cur = raw_row.iloc[0]
    new = raw_row.copy()
    new["Contract"] = w[0].selectbox("Contract", opts("Contract"), opts("Contract").index(cur["Contract"]))
    new["TechSupport"] = w[1].selectbox("Tech support", opts("TechSupport"), opts("TechSupport").index(cur["TechSupport"]))
    new["PaymentMethod"] = w[2].selectbox("Payment", opts("PaymentMethod"), opts("PaymentMethod").index(cur["PaymentMethod"]))
    new["MonthlyCharges"] = w[3].slider("Monthly charge ($)", 15.0, 120.0, float(cur["MonthlyCharges"]))
    p_new = float(cg.churn_prob(new)[0])
    st.metric("New churn risk", f"{p_new:.1%}", f"{p_new - row['churn_prob'].iloc[0]:+.1%}", delta_color="inverse")

# ----- Retention plan -----
elif page == "Retention plan":
    s = st.session_state.scored
    st.header("Budget-aware retention plan")
    st.write("Each at-risk customer gets the offer with the highest expected saving: "
             "(risk before − risk after) × customer value − offer cost. "
             "Customers are then chosen by return on cost until the budget runs out.")
    c1, c2 = st.columns(2)
    budget = c1.number_input("Campaign budget ($)", 100, 1_000_000, 5000, step=500)
    months = c2.slider("Customer value horizon (months of revenue)", 3, 24, 12)
    if st.button("Build plan", type="primary"):
        with st.spinner("Testing every offer on every at-risk customer ..."):
            plan, summ = plan_retention(cg, st.session_state.raw, budget, value_months=months)
        st.session_state.plan = (plan, summ, budget)
    if "plan" in st.session_state:
        plan, summ, b = st.session_state.plan
        c = st.columns(4)
        c[0].metric("Customers targeted", summ["selected"])
        c[1].metric("Budget used", f"${summ['spent']:,.0f}")
        c[2].metric("Expected saving", f"${summ['expected_saving']:,.0f}")
        c[3].metric("Return per $1", f"${summ['expected_saving'] / max(summ['spent'], 1):.2f}")
        if not plan.empty:
            st.bar_chart(plan["recommended_action"].value_counts())
            st.dataframe(plan, width="stretch", hide_index=True)
            d1, d2 = st.columns(2)
            d1.download_button("Download plan (CSV)", plan.to_csv(index=False), "retention_plan.csv")
            if d2.button("Save plan to database"):
                save_plan(plan, b)
                st.success("Plan saved.")

# ----- Model comparison -----
elif page == "Model comparison":
    st.header("ChurnGuard-Net vs. baseline models (test set)")
    if os.path.exists("results/model_comparison.csv"):
        t = pd.read_csv("results/model_comparison.csv")
        st.dataframe(t, width="stretch", hide_index=True)
        st.bar_chart(t.set_index("Model")[["ROC-AUC", "F1", "C-index"]])
        st.caption("C-index measures how well the model ranks WHEN customers leave. "
                   "Baselines only output a churn probability, so it is used as their risk score.")
    if os.path.exists("results/campaign_profit.csv"):
        st.subheader("Business impact: net campaign profit ($)")
        st.dataframe(pd.read_csv("results/campaign_profit.csv"), width="stretch", hide_index=True)
    if os.path.exists("results/global_importance.png"):
        st.subheader("Global churn drivers (SHAP)")
        st.image("results/global_importance.png", width=600)

# ----- History -----
elif page == "History":
    st.header("Saved predictions and plans")
    st.subheader("Prediction batches")
    st.dataframe(read_sql("SELECT * FROM batches ORDER BY batch DESC"), width="stretch")
    st.subheader("Retention plans")
    st.dataframe(read_sql("SELECT created, budget, COUNT(*) AS customers, SUM(offer_cost) AS spent, "
                          "SUM(expected_saving) AS expected_saving FROM retention_plans "
                          "GROUP BY created, budget ORDER BY created DESC"), width="stretch")

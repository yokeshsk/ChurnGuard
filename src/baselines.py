"""STEP 2 - Baseline models used in the papers we surveyed: LR, RF, XGBoost, ANN.
All use the SAME features and splits as ChurnGuard-Net, so the comparison is fair.
Run:  python -m src.baselines
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from src.preprocess import Preprocessor, get_splits
from src.metrics import best_threshold, c_index, classification_metrics


def main():
    os.makedirs("results", exist_ok=True)
    train, val, test = get_splits()
    pp = Preprocessor().fit(train)
    enc = OneHotEncoder(handle_unknown="ignore").fit(pp.transform(train)[1])

    def X(df):  # numeric + one-hot categories
        x_num, x_cat = pp.transform(df)
        return np.hstack([x_num, enc.transform(x_cat).toarray()])

    Xtr, Xva, Xte = X(train), X(val), X(test)
    ytr, yva, yte = train["churn"].values, val["churn"].values, test["churn"].values
    neg_pos = (ytr == 0).sum() / (ytr == 1).sum()

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                class_weight="balanced", random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                 subsample=0.9, colsample_bytree=0.9, scale_pos_weight=neg_pos,
                                 eval_metric="logloss", random_state=42),
        "ANN (MLP)": MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                                   max_iter=500, random_state=42),
    }
    rows, scores = [], {"customerID": test["customerID"]}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        thr = best_threshold(yva, m.predict_proba(Xva)[:, 1])
        p = m.predict_proba(Xte)[:, 1]
        r = {"Model": name, **classification_metrics(yte, p, thr),
             # baselines have no time head, so their churn probability is the risk score
             "C-index": c_index(test["tenure"], yte, p)}
        rows.append(r)
        scores[name] = p
        print(f"{name:20s} AUC={r['ROC-AUC']:.4f} F1={r['F1']:.4f} C-index={r['C-index']:.4f}")
    pd.DataFrame(rows).round(4).to_csv("results/baselines.csv", index=False)
    pd.DataFrame(scores).to_csv("results/test_scores_baselines.csv", index=False)
    print("Saved results/baselines.csv")


if __name__ == "__main__":
    main()

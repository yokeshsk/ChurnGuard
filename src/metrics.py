"""Shared evaluation metrics (classification + survival C-index)."""
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)


def best_threshold(y, p):
    """Pick the probability cut-off that gives the best F1 on validation data."""
    grid = np.linspace(0.1, 0.9, 81)
    return float(grid[np.argmax([f1_score(y, p >= t, zero_division=0) for t in grid])])


def c_index(time, event, risk):
    """Harrell's C-index: among comparable pairs, how often does the customer who
    churned earlier get the higher risk score? 0.5 = random, 1.0 = perfect."""
    time, event, risk = map(np.asarray, (time, event, risk))
    num = den = 0.0
    for i in np.where(event == 1)[0]:
        later = time > time[i]
        den += later.sum()
        num += (risk[i] > risk[later]).sum() + 0.5 * (risk[i] == risk[later]).sum()
    return float(num / den) if den else float("nan")


def classification_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    return {"Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred),
            "F1": f1_score(y, pred),
            "ROC-AUC": roc_auc_score(y, p),
            "Threshold": thr}

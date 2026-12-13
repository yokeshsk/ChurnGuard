"""Loads the trained model and scores customers (used by explain, optimizer and the app)."""
import numpy as np
import pandas as pd
import torch

from src.preprocess import BIN_MONTHS, N_BINS, Preprocessor, clean
from src.model import ChurnGuardNet

SEGMENTS = {(1, 1): "Priority: high value, high risk",
            (0, 1): "Watch: low value, high risk",
            (1, 0): "Nurture: high value, low risk",
            (0, 0): "Stable: low value, low risk"}


class ChurnGuard:
    def __init__(self, art_dir="artifacts"):
        ckpt = torch.load(f"{art_dir}/model.pt", map_location="cpu")
        self.pp = Preprocessor.load(f"{art_dir}/preprocessor.pkl")
        self.model = ChurnGuardNet(**ckpt["config"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.threshold = ckpt["threshold"]
        self.n_num = ckpt["config"]["n_num"]

    @torch.no_grad()
    def _run(self, x_num, x_cat):
        logit, tlog = self.model(torch.tensor(x_num, dtype=torch.float32),
                                 torch.tensor(x_cat, dtype=torch.long))
        return torch.sigmoid(logit).numpy(), torch.softmax(tlog, -1).numpy()

    def predict_flat(self, flat):
        """Churn probability from the flat [num | category ids] matrix (for SHAP)."""
        flat = np.asarray(flat, dtype=np.float32)
        out = [self._run(flat[i:i + 4096, :self.n_num], flat[i:i + 4096, self.n_num:].round())[0]
               for i in range(0, len(flat), 4096)]
        return np.concatenate(out)

    def churn_prob(self, df_clean):
        return self._run(*self.pp.transform(df_clean))[0]

    def score(self, df):
        """Full prediction for each customer: risk, churn window, segment."""
        d = clean(df)
        prob, pmf = self._run(*self.pp.transform(d))
        # The customer has already stayed `tenure` months, so we only look at
        # time bins from the current one onwards (conditional survival).
        t = d["tenure"].values
        cur = np.minimum(t // BIN_MONTHS, N_BINS - 1)
        mask = np.arange(N_BINS)[None, :] >= cur[:, None]
        q = pmf * mask
        q = q / q.sum(1, keepdims=True)
        k = q.argmax(1)
        months_left = np.maximum(k * BIN_MONTHS + BIN_MONTHS // 2 - t, 1)
        window = [("beyond 66 months (long-term)" if kk == N_BINS - 1 else f"in about {m} month{'' if m == 1 else 's'}")
                  for kk, m in zip(k, months_left)]
        high_value = (d["MonthlyCharges"].values >= self.pp.mc_median).astype(int)
        high_risk = (prob >= self.threshold).astype(int)
        out = d.copy()
        out["churn_prob"] = prob.round(4)
        out["risk_level"] = np.where(prob >= 0.7, "High", np.where(prob >= self.threshold, "Medium", "Low"))
        out["likely_churn_window"] = window
        out["months_left_est"] = months_left
        out["segment"] = [SEGMENTS[(v, r)] for v, r in zip(high_value, high_risk)]
        out["annual_value"] = (d["MonthlyCharges"] * 12).round(2)
        return out

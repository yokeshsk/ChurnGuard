"""STEP 4 - Train ChurnGuard-Net with the joint loss and evaluate it.
Run:  python -m src.train
Ablations for the paper:
      python -m src.train --lambda_surv 0 --tag single_task     (no survival head)
      python -m src.train --gamma 0 --alpha 0.5 --tag no_focal  (plain BCE instead of focal)
"""
import argparse
import os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.preprocess import NUM_COLS, N_BINS, Preprocessor, get_splits, make_labels
from src.model import ChurnGuardNet, focal_loss, survival_loss
from src.metrics import best_threshold, c_index, classification_metrics

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def tensors(pp, df):
    x_num, x_cat = pp.transform(df)
    y, tbin, event = make_labels(df)
    return [torch.tensor(a) for a in (x_num, x_cat, y, tbin, event)]


@torch.no_grad()
def predict(model, x_num, x_cat, bs=2048):
    """Returns churn probability (N,) and time-bin probabilities (N, N_BINS)."""
    model.eval()
    probs, pmfs = [], []
    for i in range(0, len(x_num), bs):
        logit, tlog = model(x_num[i:i + bs].to(DEVICE), x_cat[i:i + bs].to(DEVICE))
        probs.append(torch.sigmoid(logit).cpu())
        pmfs.append(torch.softmax(tlog, -1).cpu())
    return torch.cat(probs).numpy(), torch.cat(pmfs).numpy()


def time_risk(pmf):
    """Earlier expected churn bin = higher risk (used for the C-index)."""
    return -(pmf * np.arange(pmf.shape[1])).sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lambda_surv", type=float, default=0.5)   # weight of survival loss
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()

    torch.manual_seed(42); np.random.seed(42)
    os.makedirs("results", exist_ok=True); os.makedirs("artifacts", exist_ok=True)
    train, val, test = get_splits()
    pp = Preprocessor().fit(train)
    pp.save()
    tr, va, te = tensors(pp, train), tensors(pp, val), tensors(pp, test)

    config = dict(n_num=len(NUM_COLS), cards=pp.cardinalities, n_bins=N_BINS)
    model = ChurnGuardNet(**config).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    print(f"Device: {DEVICE} | parameters: {sum(p.numel() for p in model.parameters()):,}")

    best, best_state, patience = -1, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(tr[0]))
        total = 0.0
        for i in range(0, len(perm), 128):
            idx = perm[i:i + 128]
            xn, xc, y, tb, ev = [t[idx].to(DEVICE) for t in tr]
            logit, tlog = model(xn, xc)
            loss = focal_loss(logit, y, args.alpha, args.gamma) + args.lambda_surv * survival_loss(tlog, tb, ev)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(idx)
        p_va, pmf_va = predict(model, va[0], va[1])
        auc = roc_auc_score(val["churn"], p_va)
        ci = c_index(val["tenure"], val["churn"], time_risk(pmf_va))
        score = auc + (ci if args.lambda_surv > 0 else 0)  # model selection uses both tasks
        if score > best:
            best, patience = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:3d} loss {total / len(perm):.4f} val AUC {auc:.4f} val C-index {ci:.4f}")
        if patience >= 15:
            print(f"Early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    p_va, _ = predict(model, va[0], va[1])
    thr = best_threshold(val["churn"].values, p_va)
    p_te, pmf_te = predict(model, te[0], te[1])
    name = "ChurnGuard-Net" + ("" if args.tag == "main" else f" ({args.tag})")
    row = {"Model": name, **classification_metrics(test["churn"].values, p_te, thr),
           "C-index": c_index(test["tenure"], test["churn"], time_risk(pmf_te))}
    pd.DataFrame([row]).round(4).to_csv(f"results/churnguard_{args.tag}.csv", index=False)
    print("TEST:", {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})

    if args.tag == "main":
        torch.save({"state_dict": best_state, "config": config, "threshold": thr}, "artifacts/model.pt")
        pd.DataFrame({"customerID": test["customerID"], "ChurnGuard-Net": p_te}) \
            .to_csv("results/test_scores_churnguard.csv", index=False)
        print("Saved artifacts/model.pt")

    # combine everything into one comparison table
    files = ["results/baselines.csv"] + sorted(f"results/{f}" for f in os.listdir("results")
                                               if f.startswith("churnguard_"))
    table = pd.concat([pd.read_csv(f) for f in files if os.path.exists(f)])
    table.to_csv("results/model_comparison.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

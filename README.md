# ChurnGuard AI

Will a customer churn, **when**, **why**, and **what offer keeps them** at the lowest cost.

## Run it (laptop, Python 3.10+)
```bash
pip install -r requirements.txt
python -m src.preprocess          # cleans data, saves preprocessor (downloads CSV if missing)
python -m src.baselines           # LR, RF, XGBoost, ANN -> results/baselines.csv
python -m src.train               # ChurnGuard-Net (~2 min on CPU) -> artifacts/model.pt
python -m src.explain             # SHAP global drivers -> results/global_importance.png
python -m src.optimizer           # money-saved comparison -> results/campaign_profit.csv
streamlit run app.py              # dashboard at http://localhost:8501
```
A trained model and results are already included, so `streamlit run app.py` works straight away.

Ablations for the paper:
```bash
python -m src.train --lambda_surv 0 --tag single_task
python -m src.train --gamma 0 --alpha 0.5 --tag no_focal
```

## Files
| File | Job |
| --- | --- |
| src/preprocess.py | cleaning, encoding, survival labels, 70/10/20 split |
| src/baselines.py | four baseline models |
| src/model.py | ChurnGuard-Net (FT-Transformer + churn head + survival head), focal and survival losses |
| src/train.py | joint training, early stopping, test evaluation |
| src/metrics.py | Accuracy/Precision/Recall/F1/AUC, C-index |
| src/predict.py | scoring, churn window, value-risk segments |
| src/explain.py | SHAP reasons + counterfactual actions |
| src/optimizer.py | budget-aware retention plan + campaign profit metric |
| app.py | Streamlit dashboard with SQLite (churnguard.db) |

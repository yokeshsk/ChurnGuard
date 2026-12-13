"""STEP 1 - Load, clean and encode the IBM Telco churn dataset.

Important design choice (good viva point):
  `tenure` and `TotalCharges` are NOT given to the model as inputs.
  The survival head predicts *when* a customer churns (time = tenure),
  so giving tenure as an input would leak the answer. TotalCharges is
  roughly tenure x MonthlyCharges, so it would leak it too.
"""
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/telco.csv"
DATA_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
            "master/data/Telco-Customer-Churn.csv")
ART_DIR = "artifacts"

NUM_COLS = ["MonthlyCharges"]
CAT_COLS = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
            "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
            "Contract", "PaperlessBilling", "PaymentMethod"]
FEATURES = NUM_COLS + CAT_COLS
REQUIRED_COLS = ["customerID", "tenure"] + FEATURES

BIN_MONTHS = 6   # each survival time bin = 6 months
N_BINS = 12      # 12 bins x 6 months = 72 months (max tenure in the data)


def load_raw(path=DATA_PATH):
    """Read the CSV; download it automatically the first time."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("Downloading IBM Telco dataset ...")
        pd.read_csv(DATA_URL).to_csv(path, index=False)
    return pd.read_csv(path)


def clean(df):
    """Fix data types and blank values. Works with or without a Churn column."""
    df = df.copy()
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).astype(int)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df["MonthlyCharges"] = df["MonthlyCharges"].fillna(df["MonthlyCharges"].median())
    if "TotalCharges" in df:  # 11 rows have a blank TotalCharges (new customers)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str).replace({"0": "No", "1": "Yes"})
    for c in CAT_COLS:
        df[c] = df[c].astype(str).str.strip()
    if "Churn" in df:
        df["churn"] = (df["Churn"].astype(str).str.strip() == "Yes").astype(int)
    return df


def make_labels(df):
    """y = churned (0/1); tbin = survival time bin; event = 1 if churn observed.
    Customers who did not churn are 'censored': we only know they stayed >= tenure."""
    y = df["churn"].values.astype(np.float32)
    tbin = np.minimum(df["tenure"].values // BIN_MONTHS, N_BINS - 1).astype(np.int64)
    return y, tbin, y.copy()


def get_splits(seed=42):
    """70% train / 10% validation / 20% test, stratified by churn."""
    df = clean(load_raw())
    train, test = train_test_split(df, test_size=0.2, stratify=df["churn"], random_state=seed)
    train, val = train_test_split(train, test_size=0.125, stratify=train["churn"], random_state=seed)
    return [d.reset_index(drop=True) for d in (train, val, test)]


class Preprocessor:
    """Scales numeric columns and turns each category into an integer id."""

    def fit(self, df):
        self.mean = df[NUM_COLS].mean().values
        self.std = df[NUM_COLS].std().values + 1e-8
        self.cats = {c: sorted(df[c].unique().tolist()) for c in CAT_COLS}
        self.mc_median = float(df["MonthlyCharges"].median())
        return self

    @property
    def cardinalities(self):  # +1 because id 0 is reserved for "unknown value"
        return [len(self.cats[c]) + 1 for c in CAT_COLS]

    def transform(self, df):
        x_num = ((df[NUM_COLS].values - self.mean) / self.std).astype(np.float32)
        x_cat = np.stack([df[c].map({v: i + 1 for i, v in enumerate(self.cats[c])})
                          .fillna(0).astype(int).values for c in CAT_COLS], axis=1)
        return x_num, x_cat.astype(np.int64)

    def flat(self, df):
        """One numeric matrix [num | category ids] (used by SHAP)."""
        x_num, x_cat = self.transform(df)
        return np.hstack([x_num, x_cat.astype(np.float32)])

    def save(self, path=f"{ART_DIR}/preprocessor.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path=f"{ART_DIR}/preprocessor.pkl"):
        with open(path, "rb") as f:
            return pickle.load(f)


if __name__ == "__main__":
    train, val, test = get_splits()
    pp = Preprocessor().fit(train)
    pp.save()
    print(f"Train {len(train)} | Val {len(val)} | Test {len(test)}")
    print(f"Churn rate (train): {train['churn'].mean():.3f}")
    print(f"Features used ({len(FEATURES)}): {FEATURES}")
    print("Saved artifacts/preprocessor.pkl")

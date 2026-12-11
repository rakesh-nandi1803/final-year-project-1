"""Train the Sentinel fraud model on SYNTHETIC transactions with real, named fields.

Run:  python train_model.py
Creates: fraud_detection_model.joblib (same folder)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).parent
MODEL_FILE = HERE / "fraud_detection_model.joblib"

CATEGORIES = ["Groceries", "Restaurants", "Fuel", "Travel", "Utilities", "Health",
              "Entertainment", "Electronics", "Jewelry", "Gift Cards", "Online Gaming", "Crypto"]
CAT_WEIGHTS = [.20, .16, .10, .07, .09, .06, .07, .08, .03, .05, .05, .04]
CAT_RISK = {"Electronics": 1.0, "Jewelry": 1.3, "Gift Cards": 1.6, "Online Gaming": 1.0, "Crypto": 1.8, "Travel": .5}
CHANNELS = ["In-store (POS)", "Online", "ATM", "Mobile app"]

NUMERIC = ["amount", "amount_vs_avg", "hour", "day_of_week", "is_weekend", "is_night",
           "distance_from_home_km", "txns_last_24h", "account_age_days",
           "is_international", "card_present", "new_device"]
CATEGORICAL = ["merchant_category", "channel"]
FEATURES = NUMERIC + CATEGORICAL


def build_row(txn_date, txn_time, amount, category, channel, distance_km, txns_24h,
              avg_amount_30d, account_age_days, international, new_device):
    """Turn user-entered form values into one model-ready row (date -> hour, weekday...)."""
    hour = txn_time.hour
    dow = txn_date.weekday()
    avg = max(float(avg_amount_30d), 1.0)
    return pd.DataFrame([{
        "amount": float(amount),
        "amount_vs_avg": float(amount) / avg,
        "hour": hour,
        "day_of_week": dow,
        "is_weekend": int(dow >= 5),
        "is_night": int(hour < 5 or hour >= 23),
        "distance_from_home_km": float(distance_km),
        "txns_last_24h": int(txns_24h),
        "account_age_days": int(account_age_days),
        "is_international": int(bool(international)),
        "card_present": int(channel in ("In-store (POS)", "ATM")),
        "new_device": int(bool(new_device)),
        "merchant_category": category,
        "channel": channel,
    }], columns=FEATURES)


def make_data(n=40000, seed=42):
    r = np.random.default_rng(seed)
    cat = r.choice(CATEGORIES, n, p=CAT_WEIGHTS)
    channel = r.choice(CHANNELS, n, p=[.45, .30, .08, .17])
    avg = np.exp(r.normal(4.2, .7, n))
    amount = avg * np.exp(r.normal(0, .8, n))
    hour = np.clip(np.round(r.normal(14, 5.5, n)), 0, 23).astype(int)
    dow = r.integers(0, 7, n)
    dist = r.exponential(12, n)
    t24 = r.poisson(1.8, n)
    age = r.integers(1, 3650, n)
    intl = r.random(n) < .07
    dev = r.random(n) < .10
    card_present = np.isin(channel, ["In-store (POS)", "ATM"]).astype(int)
    night = ((hour < 5) | (hour >= 23)).astype(int)
    ratio = amount / np.maximum(avg, 1)

    logit = (-5.4
             + 1.0 * np.clip(np.log(ratio), -1, 4)
             + .00025 * np.minimum(amount, 8000)
             + 1.1 * night + 1.1 * intl + 1.2 * dev
             + .8 * (1 - card_present)
             + .012 * np.minimum(dist, 400)
             + .28 * np.minimum(t24, 15)
             + .9 * (age < 30)
             + np.array([CAT_RISK.get(c, 0) for c in cat])
             + r.normal(0, .15, n))
    y = (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    return pd.DataFrame({
        "amount": amount, "amount_vs_avg": ratio, "hour": hour, "day_of_week": dow,
        "is_weekend": (dow >= 5).astype(int), "is_night": night,
        "distance_from_home_km": dist, "txns_last_24h": t24, "account_age_days": age,
        "is_international": intl.astype(int), "card_present": card_present,
        "new_device": dev.astype(int), "merchant_category": cat, "channel": channel,
    })[FEATURES], y


def train(save=True, verbose=False):
    X, y = make_data()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    model = Pipeline([("prep", pre),
                      ("clf", RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=5,
                                                     class_weight="balanced", n_jobs=-1, random_state=42))])
    model.fit(Xtr, ytr)
    if verbose:
        p = model.predict_proba(Xte)[:, 1]
        print(f"Fraud rate in data: {y.mean():.2%}   ROC-AUC: {roc_auc_score(yte, p):.3f}")
        print(classification_report(yte, (p >= .5).astype(int), digits=3))
    if save:
        joblib.dump(model, MODEL_FILE, compress=3)
    return model


if __name__ == "__main__":
    train(verbose=True)
    print("Saved", MODEL_FILE)

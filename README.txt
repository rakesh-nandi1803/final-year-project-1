SENTINEL — Fraud Detection Website

1. Put these files in one folder: app.py, train_model.py, requirements.txt,
   fraud_detection_model.joblib (new one) and your existing fraud_users.db.
2. pip install -r requirements.txt
3. streamlit run app.py

Inputs now: transaction date, time, amount, merchant category, payment channel,
distance from home, transactions in last 24h, 30-day average amount, account age,
international flag, new-device flag.

To retrain the model yourself:  python train_model.py
(If the model file is missing or is the old 20-feature one, the app retrains automatically.)

IMPORTANT: the model is trained on SYNTHETIC (generated) transactions that follow simple
fraud rules. It is for a college demonstration, not real banking use.

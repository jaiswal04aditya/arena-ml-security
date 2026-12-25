"""Sample project 2: card-fraud detection, where only about 4% of rows are fraud.

Makes synthetic payments, trains XGBoost and saves it. Then test it with ARENA:

    python examples/fraud_detection.py
    arena scan    --model outputs/examples/fraud/model.joblib --data outputs/examples/fraud/payments.csv
    arena explain --model outputs/examples/fraud/model.joblib --data outputs/examples/fraud/payments.csv
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

OUT = Path("outputs/examples/fraud")


def make_payments(n: int = 12000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fraud = rng.random(n) < 0.04
    return pd.DataFrame({
        "amount": np.where(fraud, rng.lognormal(5.6, 0.8, n), rng.lognormal(3.6, 0.9, n)).round(2),
        "hour": np.where(fraud, rng.integers(0, 7, n), rng.integers(6, 24, n)),
        "km_from_home": np.where(fraud, rng.exponential(300, n), rng.exponential(12, n)).round(1),
        "payments_last_hour": np.where(fraud, rng.poisson(4, n), rng.poisson(0.4, n)),
        "card_age_days": rng.integers(1, 2000, n),
        "is_fraud": fraud.astype(int),
    })


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = make_payments()
    train, test = df[:8000], df[8000:]
    X, X_test = train.drop(columns="is_fraud"), test.drop(columns="is_fraud")
    model = XGBClassifier(n_estimators=80, max_depth=4, random_state=0).fit(X, train["is_fraud"])
    joblib.dump(model, OUT / "model.joblib")
    test.to_csv(OUT / "payments.csv", index=False)
    print(f"F1 on fraud: {f1_score(test['is_fraud'], model.predict(X_test)):.3f}. Saved to {OUT}")


if __name__ == "__main__":
    main()

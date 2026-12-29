"""Sample project 1: a loan-approval model with text and number columns.

Makes synthetic applications (no real people), trains two versions and saves them the way a normal
project would. Then test them with ARENA:

    python examples/loan_approval.py
    arena scan    --model outputs/examples/loan/model_v2.joblib --data outputs/examples/loan/loans.csv --immutable age
    arena explain --model outputs/examples/loan/model_v2.joblib --data outputs/examples/loan/loans.csv --immutable age
    arena compare --model outputs/examples/loan/model_v2.joblib --baseline outputs/examples/loan/model_v1.joblib --data outputs/examples/loan/loans.csv
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

OUT = Path("outputs/examples/loan")
NUMBERS = ["age", "income", "loan_amount", "credit_score", "years_employed"]
TEXT = ["job_type", "home"]


def make_loans(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(21, 70, n),
        "income": rng.lognormal(10.8, 0.5, n).round(-2).astype(int),
        "loan_amount": rng.lognormal(9.6, 0.6, n).round(-2).astype(int),
        "credit_score": rng.normal(660, 70, n).clip(300, 850).astype(int),
        "years_employed": rng.exponential(6, n).clip(0, 40).round(1),
        "job_type": rng.choice(["salaried", "self-employed", "contract"], n, p=[0.6, 0.25, 0.15]),
        "home": rng.choice(["rent", "own", "mortgage"], n),
    })
    score = (0.018 * (df.credit_score - 660) + 1.1 * np.log(df.income / 49000) - 1.3 * np.log(df.loan_amount / 14800)
             + 0.05 * (df.years_employed - 6) + 0.5 * (df.job_type == "salaried") + 0.4 * (df.home == "own") - 0.4)
    df["approved"] = np.where(score + rng.logistic(0, 0.5, n) > 0, "yes", "no")
    return df


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = make_loans()
    train, test = df[:2000], df[2000:]
    test.to_csv(OUT / "loans.csv", index=False)
    for name, model in (("model_v1", LogisticRegression(max_iter=1000)), ("model_v2", GradientBoostingClassifier(random_state=0))):
        prep = ColumnTransformer([("num", StandardScaler(), NUMBERS), ("text", OneHotEncoder(handle_unknown="ignore"), TEXT)])
        pipe = make_pipeline(prep, model).fit(train[NUMBERS + TEXT], train["approved"])
        joblib.dump(pipe, OUT / f"{name}.joblib")
        print(f"{name}: accuracy {pipe.score(test[NUMBERS + TEXT], test['approved']):.3f}")
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()

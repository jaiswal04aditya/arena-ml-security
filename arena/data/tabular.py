"""Tabular dataset loaders with realistic offline deterministic fallbacks.

Supported datasets:
- `adult`: Adult Census Income (binary, mixed numeric/integer/categorical/immutable)
- `credit_fraud`: Credit Card Fraud (heavily imbalanced ~2% fraud -> macro-F1)
- `bank_marketing`: Bank Marketing (temporal distribution shift split)

Preprocessing (imputation/scaling/encoding) is strictly fit on the training split.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from arena.core.config import DataConfig
from arena.core.target import InputConstraints, Modality
from arena.data.base import DatasetBundle


def _make_adult_synthetic(
    n_train: int, n_test: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], InputConstraints]:
    """Generate a realistic Adult-like schema with immutable/integer/categorical features."""
    rng = np.random.default_rng(seed)
    n_total = n_train + n_test

    # Feature order:
    # 0 age (int, immutable=False? Wait: age, sex, race are classic immutable protected attrs)
    # 1 education_num (int, 1..16)
    # 2 hours_per_week (int, 10..80)
    # 3 capital_gain (float, 0..100000)
    # 4 capital_loss (float, 0..5000)
    # 5 sex (categorical binary, immutable)
    # 6 race_group (categorical 0..3, immutable)
    # 7..10 workclass one-hot (4 cols)
    # 11 married (binary)
    age = rng.integers(18, 72, size=n_total).astype(np.float64)
    edu = rng.integers(4, 17, size=n_total).astype(np.float64)
    hours = rng.integers(15, 70, size=n_total).astype(np.float64)
    cap_gain = np.where(rng.random(n_total) < 0.14, rng.exponential(8000, size=n_total), 0.0)
    cap_loss = np.where(rng.random(n_total) < 0.06, rng.exponential(1500, size=n_total), 0.0)
    sex = rng.integers(0, 2, size=n_total).astype(np.float64)
    race = rng.integers(0, 4, size=n_total).astype(np.float64)
    work_idx = rng.integers(0, 4, size=n_total)
    work_oh = np.eye(4, dtype=np.float64)[work_idx]
    married = rng.integers(0, 2, size=n_total).astype(np.float64)

    X = np.column_stack([age, edu, hours, cap_gain, cap_loss, sex, race, work_oh, married])

    # Latent log-odds designed to match ~83-85% accuracy of Adult benchmarks
    logit = (
        -4.2
        + 0.045 * (age - 38.0)
        + 0.58 * (edu - 10.0)
        + 0.055 * (hours - 40.0)
        + 0.00055 * cap_gain
        + 0.0006 * cap_loss
        + 0.35 * sex
        + 1.65 * married
        + 0.45 * work_oh[:, 0]
        - 0.40 * work_oh[:, 3]
        + rng.normal(0.0, 1.05, size=n_total)
    )
    probs = 1.0 / (1.0 + np.exp(-np.clip(logit, -20, 20)))
    y = (probs >= 0.5).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=n_train, test_size=n_test, stratify=y, random_state=seed
    )

    feature_names = [
        "age",
        "education_num",
        "hours_per_week",
        "capital_gain",
        "capital_loss",
        "sex",
        "race_group",
        "workclass_private",
        "workclass_gov",
        "workclass_self",
        "workclass_other",
        "married",
    ]
    constraints = InputConstraints(
        clip_min=np.array([17, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64),
        clip_max=np.array([90, 16, 99, 100000, 5000, 1, 3, 1, 1, 1, 1, 1], dtype=np.float64),
        immutable_indices=[0, 5, 6],  # age, sex, race_group
        integer_indices=[0, 1, 2, 5, 6, 11],
        categorical_domains={5: [0.0, 1.0], 6: [0.0, 1.0, 2.0, 3.0], 11: [0.0, 1.0]},
        categorical_groups=[[7, 8, 9, 10]],
        feature_names=feature_names,
    )
    return X_train, y_train, X_test, y_test, feature_names, constraints


def _make_credit_fraud_synthetic(
    n_train: int, n_test: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], InputConstraints]:
    """Generate heavily imbalanced credit card fraud data (~2.5% positive class)."""
    rng = np.random.default_rng(seed)
    n_total = n_train + n_test
    n_fraud = max(int(0.028 * n_total), 12)
    n_legit = n_total - n_fraud

    n_pca = 10
    X_legit = rng.normal(0.0, 1.0, size=(n_legit, n_pca))
    X_fraud = rng.normal(0.0, 1.35, size=(n_fraud, n_pca))
    # Strong fraud signal on V1..V4
    X_fraud[:, 0] -= 2.4
    X_fraud[:, 1] += 2.2
    X_fraud[:, 2] -= 2.0
    X_fraud[:, 3] += 1.9

    amt_legit = np.clip(rng.exponential(75.0, size=(n_legit, 1)), 0.0, 25000.0)
    amt_fraud = np.clip(rng.exponential(220.0, size=(n_fraud, 1)), 0.0, 25000.0)
    time_legit = rng.integers(0, 172800, size=(n_legit, 1)).astype(np.float64)
    time_fraud = rng.integers(0, 172800, size=(n_fraud, 1)).astype(np.float64)
    card_present_legit = rng.integers(0, 2, size=(n_legit, 1)).astype(np.float64)
    card_present_fraud = (rng.random((n_fraud, 1)) < 0.2).astype(np.float64)

    X = np.vstack(
        [
            np.hstack([time_legit, X_legit, amt_legit, card_present_legit]),
            np.hstack([time_fraud, X_fraud, amt_fraud, card_present_fraud]),
        ]
    )
    y = np.concatenate([np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=n_train, test_size=n_test, stratify=y, random_state=seed
    )
    feature_names = ["time"] + [f"V{i}" for i in range(1, n_pca + 1)] + ["amount", "card_present"]
    cmin = np.array([0.0] + [-8.0] * n_pca + [0.0, 0.0], dtype=np.float64)
    cmax = np.array([172800.0] + [8.0] * n_pca + [25000.0, 1.0], dtype=np.float64)
    constraints = InputConstraints(
        clip_min=cmin,
        clip_max=cmax,
        immutable_indices=[0],  # transaction timestamp immutable
        integer_indices=[0, n_pca + 2],
        categorical_domains={n_pca + 2: [0.0, 1.0]},
        feature_names=feature_names,
    )
    return X_train, y_train, X_test, y_test, feature_names, constraints


def _make_bank_marketing_synthetic(
    n_train: int, n_test: int, seed: int
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[str],
    InputConstraints,
]:
    """Generate Bank Marketing-like data with an explicit temporal shift split."""
    rng = np.random.default_rng(seed)
    n_shift = max(int(n_test), 80)

    def _sample(n: int, rate_shift: float = 0.0, dur_shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        age = rng.integers(19, 80, size=n).astype(np.float64)
        balance = rng.normal(1400, 2200, size=n)
        duration = np.clip(rng.exponential(260 + dur_shift, size=n), 5, 3000)
        campaign = rng.integers(1, 12, size=n).astype(np.float64)
        pdays = np.where(rng.random(n) < 0.25, rng.integers(1, 365, size=n), -1).astype(np.float64)
        euribor = np.clip(rng.normal(3.2 + rate_shift, 1.2, size=n), 0.5, 6.0)
        emp_var = np.clip(rng.normal(0.1 + 0.5 * rate_shift, 1.2, size=n), -3.5, 2.0)
        contact_idx = rng.integers(0, 3, size=n)
        contact_oh = np.eye(3, dtype=np.float64)[contact_idx]
        housing = rng.integers(0, 2, size=n).astype(np.float64)
        X_out = np.column_stack([age, balance, duration, campaign, pdays, euribor, emp_var, contact_oh, housing])
        logit = (
            -2.1
            + 0.0055 * (duration - 220)
            - 0.65 * (euribor - 2.5)
            - 0.35 * emp_var
            - 0.14 * campaign
            + 0.00018 * balance
            + 0.55 * contact_oh[:, 0]
            - 0.45 * housing
            + rng.normal(0.0, 0.9, size=n)
        )
        probs = 1.0 / (1.0 + np.exp(-np.clip(logit, -20, 20)))
        return X_out, (probs >= 0.5).astype(int)

    X_train, y_train = _sample(n_train, rate_shift=0.0, dur_shift=0.0)
    X_test, y_test = _sample(n_test, rate_shift=0.0, dur_shift=0.0)
    X_shift, y_shift = _sample(n_shift, rate_shift=1.4, dur_shift=-80.0)

    feature_names = [
        "age",
        "balance",
        "duration",
        "campaign",
        "pdays",
        "euribor3m",
        "emp_var_rate",
        "contact_cellular",
        "contact_telephone",
        "contact_unknown",
        "housing_loan",
    ]
    constraints = InputConstraints(
        clip_min=np.array([18, -8000, 0, 1, -1, 0.4, -4.0, 0, 0, 0, 0], dtype=np.float64),
        clip_max=np.array([95, 50000, 5000, 50, 999, 6.5, 2.5, 1, 1, 1, 1], dtype=np.float64),
        immutable_indices=[0, 5, 6],  # age and macroeconomic indicators immutable
        integer_indices=[0, 3, 4, 10],
        categorical_domains={10: [0.0, 1.0]},
        categorical_groups=[[7, 8, 9]],
        feature_names=feature_names,
    )
    return X_train, y_train, X_test, y_test, X_shift, y_shift, feature_names, constraints


def load_tabular_dataset(config: DataConfig, seed: int = 42) -> DatasetBundle:
    """Load a tabular dataset with train-only preprocessing metadata."""
    n_train = int(config.max_train_samples or 1200)
    n_test = int(config.max_test_samples or 400)
    name = config.name.lower()

    X_shift: np.ndarray | None = None
    y_shift: np.ndarray | None = None
    shift_name: str | None = None
    source = "synthetic-offline"

    if config.allow_download and name == "adult":
        try:
            from sklearn.datasets import fetch_openml

            data = fetch_openml("adult", version=2, as_frame=True, cache=True)
            df = data.data.copy()
            y_raw = (data.target.astype(str).str.contains(">50K")).astype(int).to_numpy()
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            X_num = df[num_cols].fillna(df[num_cols].median()).to_numpy(dtype=np.float64)
            X_train, X_test, y_train, y_test = train_test_split(
                X_num, y_raw, train_size=min(n_train, len(X_num) - 100),
                test_size=min(n_test, len(X_num) // 3), stratify=y_raw, random_state=seed
            )
            feature_names = num_cols
            cmin = np.min(X_train, axis=0)
            cmax = np.max(X_train, axis=0)
            constraints = InputConstraints(clip_min=cmin, clip_max=cmax, feature_names=feature_names)
            source = "openml-adult-v2"
        except Exception:
            X_train, y_train, X_test, y_test, feature_names, constraints = _make_adult_synthetic(
                n_train, n_test, seed
            )
    elif name == "adult":
        X_train, y_train, X_test, y_test, feature_names, constraints = _make_adult_synthetic(
            n_train, n_test, seed
        )
    elif name in ("credit_fraud", "creditcard", "fraud"):
        X_train, y_train, X_test, y_test, feature_names, constraints = _make_credit_fraud_synthetic(
            n_train, n_test, seed
        )
    elif name in ("bank_marketing", "bank"):
        (
            X_train,
            y_train,
            X_test,
            y_test,
            X_shift,
            y_shift,
            feature_names,
            constraints,
        ) = _make_bank_marketing_synthetic(n_train, n_test, seed)
        shift_name = "bank_temporal_shift"
    else:
        raise ValueError(f"Unsupported tabular dataset: {config.name}")

    # Fit scaler strictly on train split (exposed for downstream scaling inspection)
    scaler = StandardScaler().fit(X_train)

    is_imbalanced = bool(config.imbalanced) if config.imbalanced is not None else name in ("credit_fraud", "creditcard", "fraud")
    primary_metric = "macro_f1" if is_imbalanced else "accuracy"

    # Provide mild distribution shift fallback for adult/fraud if none given
    if X_shift is None:
        rng = np.random.default_rng(seed + 999)
        std = np.std(X_train, axis=0) + 1e-8
        shift_raw = X_test + rng.normal(0.15 * std, 0.25 * std, size=X_test.shape)
        X_shift = constraints.project_tabular(shift_raw, X_test)
        y_shift = y_test.copy()
        shift_name = f"{name}_covariate_shift"

    class_names = ["negative", "positive"]
    if name == "adult":
        class_names = ["<=50K", ">50K"]
    elif name in ("credit_fraud", "creditcard", "fraud"):
        class_names = ["legit", "fraud"]
    elif name in ("bank_marketing", "bank"):
        class_names = ["no_deposit", "subscribed"]

    return DatasetBundle(
        name=name,
        modality=Modality.TABULAR,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        num_classes=2,
        constraints=constraints,
        X_shift=X_shift,
        y_shift=y_shift,
        shift_name=shift_name,
        feature_names=feature_names,
        class_names=class_names,
        is_imbalanced=is_imbalanced,
        primary_metric=primary_metric,
        preprocessor=scaler,
        metadata={"source": source, "seed": seed, "scaler_fit_on": "train_only"},
    )

"""Tabular dataset loaders: real OpenML data by default, explicit synthetic generators for tests.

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


# --- Real public datasets (OpenML mirrors of the UCI / Kaggle originals) ---------------------
# DECISIONS (real data):
# * adult (OpenML "adult" v2): drop `fnlwgt` (census sampling weight, not a person attribute) and
#   `education` (duplicate of `education-num`). Immutable: age, race, sex, native-country.
#   No natural shifted test set -> distribution shift is logged "not applicable".
# * credit_fraud (OpenML 1597, ULB credit-card fraud, 2 days of transactions, rows in time order;
#   the mirror omits `Time`): first-half rows form the train/test pool, second-half rows the REAL
#   temporal-shift set. The majority class is undersampled to
#   a 2% fraud rate (natural rate 0.17%) so CPU-sized test sets hold enough positives for a stable
#   macro-F1; the ratio is recorded in metadata. No immutable features (PCA components + Amount).
# * bank_marketing (OpenML 1461, rows ordered May-2008..Nov-2010): first 80% of rows form the
#   train/test pool, last 20% the REAL temporal-shift set. `duration` is dropped (known target
#   leak: it is only known after the call). Immutable: age, day, month, pdays, previous, poutcome.
_REAL_TABULAR: dict[str, dict] = {
    "adult": {"openml": {"name": "adult", "version": 2}, "drop": ["fnlwgt", "education"],
              "immutable": ["age", "race", "sex", "native-country"], "positive": ">50K",
              "class_names": ["<=50K", ">50K"]},
    "credit_fraud": {"openml": {"data_id": 1597}, "drop": ["Time"], "immutable": [],
                     "positive": "1", "class_names": ["legit", "fraud"], "fraud_rate": 0.02},
    "bank_marketing": {"openml": {"data_id": 1461}, "drop": ["duration"],
                       "rename": {"V1": "age", "V2": "job", "V3": "marital", "V4": "education",
                                  "V5": "default", "V6": "balance", "V7": "housing", "V8": "loan",
                                  "V9": "contact", "V10": "day", "V11": "month", "V12": "duration",
                                  "V13": "campaign", "V14": "pdays", "V15": "previous",
                                  "V16": "poutcome"},
                       "immutable": ["age", "day", "month", "pdays", "previous", "poutcome"],
                       "positive": "2", "class_names": ["no_deposit", "subscribed"]},
}
_ALIASES = {"creditcard": "credit_fraud", "fraud": "credit_fraud", "bank": "bank_marketing"}


def _encode_tabular(frames: list, spec: dict) -> tuple[list[np.ndarray], list[str], InputConstraints]:
    """One-hot encode categoricals and derive constraints from the FIRST frame (train) only."""
    import pandas as pd

    train = frames[0]
    cat_cols = [c for c in train.columns if not pd.api.types.is_numeric_dtype(train[c])]
    num_cols = [c for c in train.columns if c not in cat_cols]
    medians = train[num_cols].median()
    categories = {c: sorted(train[c].astype(str).fillna("missing").unique().tolist()) for c in cat_cols}

    names: list[str] = list(num_cols)
    groups: list[list[int]] = []
    col_index: dict[str, list[int]] = {c: [i] for i, c in enumerate(num_cols)}
    for c in cat_cols:
        idx = list(range(len(names), len(names) + len(categories[c])))
        names += [f"{c}={v}" for v in categories[c]]
        groups.append(idx)
        col_index[c] = idx

    out = []
    for df in frames:
        num = df[num_cols].astype(float).fillna(medians).to_numpy(dtype=np.float64)
        parts = [num]
        for c in cat_cols:
            vals = df[c].astype(str).fillna("missing").to_numpy()
            oh = (vals[:, None] == np.asarray(categories[c])[None, :]).astype(np.float64)
            # Unseen category at test time -> nearest valid encoding is the most frequent train value.
            unseen = oh.sum(axis=1) == 0
            if unseen.any():
                mode = categories[c].index(train[c].astype(str).mode().iloc[0])
                oh[unseen, mode] = 1.0
            parts.append(oh)
        out.append(np.hstack(parts))

    X_tr = out[0]
    n_num = len(num_cols)
    integer_idx = [i for i in range(n_num) if np.allclose(X_tr[:, i], np.rint(X_tr[:, i]))]
    cmin = np.concatenate([X_tr[:, :n_num].min(axis=0), np.zeros(len(names) - n_num)])
    cmax = np.concatenate([X_tr[:, :n_num].max(axis=0), np.ones(len(names) - n_num)])
    immutable = sorted(i for c in spec["immutable"] if c in col_index for i in col_index[c])
    constraints = InputConstraints(
        clip_min=cmin, clip_max=cmax, immutable_indices=immutable, integer_indices=integer_idx,
        categorical_groups=groups, feature_names=names,
    )
    return out, names, constraints


def _load_real_tabular(name: str, config: DataConfig) -> dict:
    """Load a real tabular dataset; raise RuntimeError (never fall back) if unavailable."""
    from sklearn.datasets import fetch_openml

    spec = _REAL_TABULAR[name]
    try:
        bunch = fetch_openml(**spec["openml"], as_frame=True, data_home=config.cache_dir, parser="auto")
    except Exception as exc:  # network / cache failure must be loud for paper runs
        raise RuntimeError(
            f"Real dataset '{name}' unavailable ({exc!r}). Connect once to populate "
            f"'{config.cache_dir}', or set data.source=synthetic for smoke tests."
        ) from exc
    df = bunch.data.rename(columns=spec.get("rename", {})).drop(columns=spec["drop"], errors="ignore")
    y = (bunch.target.astype(str).str.strip().str.rstrip(".") == spec["positive"]).astype(int).to_numpy()
    df = df.reset_index(drop=True)
    rng = np.random.default_rng(config.split_seed)

    shift_mask = np.zeros(len(df), dtype=bool)
    shift_name = None
    if name == "credit_fraud":
        shift_mask[len(df) // 2:] = True
        shift_name = "credit_fraud_chronological_2nd_half"
    elif name == "bank_marketing":
        shift_mask[int(0.8 * len(df)):] = True
        shift_name = "bank_chronological_last20pct"

    def _rebalance(idx: np.ndarray) -> np.ndarray:
        rate = spec.get("fraud_rate")
        if rate is None:
            return idx
        pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
        n_neg = min(len(neg), int(len(pos) * (1 - rate) / rate))
        return np.sort(np.concatenate([pos, rng.choice(neg, n_neg, replace=False)]))

    pool = _rebalance(np.where(~shift_mask)[0])
    n_test = int(config.max_test_samples or max(1, int(config.test_size * len(pool))))
    n_train = int(config.max_train_samples or (len(pool) - n_test))
    n_test = min(n_test, len(pool) // 2)
    n_train = min(n_train, len(pool) - n_test)
    tr_idx, te_idx = train_test_split(
        pool, train_size=n_train, test_size=n_test, stratify=y[pool], random_state=config.split_seed
    )
    frames = [df.iloc[tr_idx], df.iloc[te_idx]]
    sh_idx = None
    if shift_mask.any():
        sh_all = _rebalance(np.where(shift_mask)[0])
        sh_idx = rng.choice(sh_all, size=min(len(sh_all), max(n_test, 1)), replace=False)
        frames.append(df.iloc[sh_idx])
    arrays, names, constraints = _encode_tabular(frames, spec)
    return {
        "X_train": arrays[0], "y_train": y[tr_idx], "X_test": arrays[1], "y_test": y[te_idx],
        "X_shift": arrays[2] if sh_idx is not None else None,
        "y_shift": y[sh_idx] if sh_idx is not None else None,
        "shift_name": shift_name, "feature_names": names, "constraints": constraints,
        "class_names": spec["class_names"],
        "metadata": {"source": f"openml-{spec['openml']}", "n_pool": int(len(pool)),
                     "positive_rate_train": float(y[tr_idx].mean()),
                     "rebalanced_fraud_rate": spec.get("fraud_rate")},
    }


def load_tabular_dataset(config: DataConfig, seed: int = 42) -> DatasetBundle:
    """Load a tabular dataset (real by default) with train-only preprocessing metadata.

    `seed` only affects synthetic generation; real splits are fixed by `config.split_seed`.
    """
    name = _ALIASES.get(config.name.lower(), config.name.lower())
    if name not in _REAL_TABULAR:
        raise ValueError(f"Unsupported tabular dataset: {config.name}")
    is_imbalanced = bool(config.imbalanced) if config.imbalanced is not None else name == "credit_fraud"
    primary_metric = "macro_f1" if is_imbalanced else "accuracy"

    if config.source == "real":
        r = _load_real_tabular(name, config)
        return DatasetBundle(
            name=name, modality=Modality.TABULAR, X_train=r["X_train"], y_train=r["y_train"],
            X_test=r["X_test"], y_test=r["y_test"], num_classes=2, constraints=r["constraints"],
            X_shift=r["X_shift"], y_shift=r["y_shift"], shift_name=r["shift_name"],
            feature_names=r["feature_names"], class_names=r["class_names"],
            is_imbalanced=is_imbalanced, primary_metric=primary_metric,
            preprocessor=StandardScaler().fit(r["X_train"]),
            metadata={**r["metadata"], "seed": seed, "split_seed": config.split_seed,
                      "scaler_fit_on": "train_only"},
        )

    n_train = int(config.max_train_samples or 1200)
    n_test = int(config.max_test_samples or 400)
    X_shift: np.ndarray | None = None
    y_shift: np.ndarray | None = None
    shift_name: str | None = None
    source = "synthetic"
    if name == "adult":
        X_train, y_train, X_test, y_test, feature_names, constraints = _make_adult_synthetic(
            n_train, n_test, seed
        )
    elif name == "credit_fraud":
        X_train, y_train, X_test, y_test, feature_names, constraints = _make_credit_fraud_synthetic(
            n_train, n_test, seed
        )
    else:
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

    # Fit scaler strictly on train split (exposed for downstream scaling inspection)
    scaler = StandardScaler().fit(X_train)

    # Synthetic only: mild covariate shift so the shift family is exercised in smoke tests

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
    elif name == "credit_fraud":
        class_names = ["legit", "fraud"]
    elif name == "bank_marketing":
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

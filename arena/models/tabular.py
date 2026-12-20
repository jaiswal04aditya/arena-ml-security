"""Model trainers for tabular classifiers (sklearn, XGBoost, PyTorch MLP)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from arena.core.config import ModelConfig
from arena.core.target import PyTorchTarget, SklearnTarget, Target, XGBoostTarget
from arena.data.base import DatasetBundle


def _build_torch_mlp(input_dim: int, num_classes: int, hidden_dims: list[int]) -> Any:
    import torch.nn as nn

    layers: list[nn.Module] = []
    prev = input_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ReLU())
        prev = h
    layers.append(nn.Linear(prev, num_classes))
    return nn.Sequential(*layers)


def fgsm_rs_batch(model: Any, criterion: Any, bx: Any, by: Any, eps: Any, lo: Any, hi: Any) -> Any:
    """FGSM with random start (Wong, Rice & Kolter, 2020): one adversarial training batch.

    `eps`, `lo`, `hi` are scalars or tensors broadcastable to `bx`; step size is 1.25 * eps.
    """
    import torch

    eps, lo, hi = (torch.as_tensor(v, dtype=bx.dtype, device=bx.device) for v in (eps, lo, hi))
    delta = (torch.rand_like(bx) * 2 - 1) * eps
    delta.requires_grad_(True)
    was_training = model.training
    loss = criterion(model(torch.clamp(bx + delta, lo, hi)), by)
    (grad,) = torch.autograd.grad(loss, delta)
    delta = torch.max(torch.min(delta.detach() + 1.25 * eps * grad.sign(), eps), -eps)
    model.train(was_training)
    return torch.clamp(bx + delta, lo, hi).detach()


def pgd_batch(model: Any, criterion: Any, bx: Any, by: Any, eps: Any, lo: Any, hi: Any, steps: int = 7) -> Any:
    """Multi-step PGD adversarial training batch (Madry et al., 2018): random start, `steps` signed
    gradient steps of 2.5 * eps / steps, projected to the eps ball and the box. Phase H3 ablation."""
    import torch

    eps, lo, hi = (torch.as_tensor(v, dtype=bx.dtype, device=bx.device) for v in (eps, lo, hi))
    alpha = 2.5 * eps / steps
    was_training = model.training
    delta = (torch.rand_like(bx) * 2 - 1) * eps
    for _ in range(steps):
        delta.requires_grad_(True)
        loss = criterion(model(torch.clamp(bx + delta, lo, hi)), by)
        (grad,) = torch.autograd.grad(loss, delta)
        delta = torch.max(torch.min(delta.detach() + alpha * grad.sign(), eps), -eps)
    model.train(was_training)
    return torch.clamp(bx + delta, lo, hi).detach()


def adv_batch(method: str) -> Any:
    """In-loop adversarial example generator by name: fgsm_rs (default) or pgd."""
    return pgd_batch if method == "pgd" else fgsm_rs_batch


def train_tabular_model(
    dataset: DatasetBundle,
    config: ModelConfig,
    seed: int = 42,
    device: str = "cpu",
    X_override: np.ndarray | None = None,
    y_override: np.ndarray | None = None,
) -> Target:
    """Train a tabular baseline classifier and wrap it as a Target."""
    X_train = np.asarray(dataset.X_train if X_override is None else X_override, dtype=np.float64)
    y_train = np.asarray(dataset.y_train if y_override is None else y_override, dtype=int)
    name = config.name.lower()

    if name in ("logreg", "logistic_regression", "lr"):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=int(config.params.get("max_iter", 500)),
                        C=float(config.params.get("C", 1.0)),
                        class_weight="balanced" if dataset.is_imbalanced else None,
                        random_state=seed,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        return SklearnTarget(
            pipe,
            modality=dataset.modality,
            num_classes=dataset.num_classes,
            constraints=dataset.constraints,
            name=f"{dataset.name}_logreg",
            metadata={"family": "sklearn", "model_name": "logreg"},
        )

    if name in ("rf", "random_forest"):
        clf = RandomForestClassifier(
            n_estimators=int(config.n_estimators),
            max_depth=int(config.max_depth) if config.max_depth > 0 else None,
            class_weight="balanced" if dataset.is_imbalanced else None,
            random_state=seed,
            n_jobs=1,
        )
        clf.fit(X_train, y_train)
        return SklearnTarget(
            clf,
            modality=dataset.modality,
            num_classes=dataset.num_classes,
            constraints=dataset.constraints,
            name=f"{dataset.name}_rf",
            metadata={"family": "sklearn", "model_name": "rf"},
        )

    if name in ("xgb", "xgboost"):
        import xgboost as xgb

        # Compute scale_pos_weight for imbalanced binary tasks
        scale_pos = 1.0
        if dataset.is_imbalanced and dataset.num_classes == 2:
            n_pos = max(int(np.sum(y_train == 1)), 1)
            n_neg = max(int(np.sum(y_train == 0)), 1)
            scale_pos = float(n_neg / n_pos)

        clf = xgb.XGBClassifier(
            n_estimators=int(config.n_estimators),
            max_depth=int(config.max_depth),
            learning_rate=float(config.params.get("learning_rate", 0.1)),
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=scale_pos,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )
        clf.fit(X_train.astype(np.float32), y_train)
        return XGBoostTarget(
            clf,
            modality=dataset.modality,
            num_classes=dataset.num_classes,
            constraints=dataset.constraints,
            name=f"{dataset.name}_xgboost",
            metadata={"family": "xgboost", "model_name": "xgboost"},
        )

    if name in ("mlp_sklearn",):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=tuple(config.hidden_dims),
                        max_iter=int(config.params.get("max_iter", 200)),
                        random_state=seed,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        return SklearnTarget(
            pipe,
            modality=dataset.modality,
            num_classes=dataset.num_classes,
            constraints=dataset.constraints,
            name=f"{dataset.name}_mlp_sklearn",
            metadata={"family": "sklearn", "model_name": "mlp_sklearn"},
        )

    if name in ("mlp", "torch_mlp"):
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        scaler = StandardScaler().fit(X_train)
        mean = scaler.mean_.astype(np.float32)
        scale = np.where(scaler.scale_ < 1e-12, 1.0, scaler.scale_).astype(np.float32)

        class ScaledMLP(nn.Module):
            """MLP with embedded train-only standardization so gradients flow in raw space."""

            def __init__(self, net: nn.Module, mu: np.ndarray, sd: np.ndarray) -> None:
                super().__init__()
                self.register_buffer("mu", torch.from_numpy(mu))
                self.register_buffer("sd", torch.from_numpy(sd))
                self.net = net

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.net((x - self.mu) / self.sd)

        net = _build_torch_mlp(X_train.shape[1], dataset.num_classes, config.hidden_dims)
        model = ScaledMLP(net, mean, scale).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=float(config.learning_rate))

        # Class weighting for imbalanced data
        weight = None
        if dataset.is_imbalanced:
            counts = np.bincount(y_train, minlength=dataset.num_classes).astype(np.float32)
            counts = np.maximum(counts, 1.0)
            w = counts.sum() / (dataset.num_classes * counts)
            weight = torch.from_numpy(w).to(device)
        criterion = nn.CrossEntropyLoss(weight=weight)

        # DECISIONS (Phase B4): early stopping on a stratified 10% validation split (patience 3 on
        # validation loss, best weights restored) so `epochs` is an upper bound, not a schedule
        # that over- or under-fits per dataset. Disabled with params.early_stopping=False.
        val = None
        if bool(config.params.get("early_stopping", True)) and len(y_train) >= 50:
            from sklearn.model_selection import train_test_split

            strat = y_train if np.bincount(y_train).min() >= 2 else None
            tr_i, va_i = train_test_split(np.arange(len(y_train)), test_size=0.1, stratify=strat, random_state=seed)
            val = (torch.from_numpy(X_train[va_i].astype(np.float32)).to(device), torch.from_numpy(y_train[va_i].astype(np.int64)).to(device))
            X_train, y_train = X_train[tr_i], y_train[tr_i]
        ds = TensorDataset(
            torch.from_numpy(X_train.astype(np.float32)),
            torch.from_numpy(y_train.astype(np.int64)),
        )
        loader = DataLoader(ds, batch_size=max(16, int(config.batch_size)), shuffle=True)
        model.train()
        epochs = max(1, int(config.epochs))
        best = (np.inf, None, 0)  # (val loss, state, epochs without improvement)
        adv_eps = float(config.params.get("adv_eps", 0.0))
        cons = dataset.constraints
        lo = torch.as_tensor(np.broadcast_to(cons.clip_min if cons.clip_min is not None else -np.inf, scale.shape).astype(np.float32)).to(device)
        hi = torch.as_tensor(np.broadcast_to(cons.clip_max if cons.clip_max is not None else np.inf, scale.shape).astype(np.float32)).to(device)
        eps_vec = torch.from_numpy(adv_eps * scale).to(device)  # epsilon in per-feature std units
        for _ in range(epochs):
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                if adv_eps > 0:
                    # shortcut: relaxed (box-only) constraints inside the training loop; attacks at
                    # evaluation time use the full integer/one-hot/immutable projection.
                    bx = adv_batch(str(config.params.get("adv_method", "fgsm_rs")))(model, criterion, bx, by, eps_vec, lo, hi)
                opt.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                opt.step()
            if val is not None:
                model.eval()
                with torch.no_grad():
                    vl = float(criterion(model(val[0]), val[1]))
                model.train()
                if vl < best[0] - 1e-4:
                    best = (vl, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0)
                elif best[2] + 1 >= 3:
                    break
                else:
                    best = (best[0], best[1], best[2] + 1)
        if best[1] is not None:
            model.load_state_dict(best[1])
        model.eval()
        return PyTorchTarget(
            model,
            modality=dataset.modality,
            num_classes=dataset.num_classes,
            constraints=dataset.constraints,
            device=device,
            name=f"{dataset.name}_mlp",
            metadata={"family": "pytorch", "model_name": "mlp"},
        )

    raise ValueError(f"Unsupported tabular model: {config.name}")

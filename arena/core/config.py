"""Pydantic configuration models, canonical hashing, and environment helpers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, Field

ModalityLiteral = Literal["image", "tabular", "text"]

TRACKED_PACKAGES = [
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "xgboost",
    "torch",
    "torchvision",
    "transformers",
    "datasets",
    "onnxruntime",
    "adversarial-robustness-toolbox",
    "foolbox",
    "textattack",
    "pydantic",
    "typer",
    "streamlit",
    "plotly",
    "mlflow",
    "weasyprint",
    "reportlab",
    "pyarrow",
    "joblib",
]


def detect_device(preferred: str = "auto") -> str:
    """Detect best compute device, CPU-first if CUDA/MPS unavailable."""
    if preferred and preferred != "auto":
        return preferred
    if os.environ.get("ARENA_DEVICE"):
        return os.environ["ARENA_DEVICE"]
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def set_global_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def collect_library_versions() -> dict[str, str]:
    """Return installed versions of key ML and tooling libraries."""
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def compute_config_hash(config_dict: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hash of a configuration dictionary."""
    canonical = json.dumps(config_dict, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class DataConfig(BaseModel):
    """Dataset configuration."""

    name: str = "adult"
    modality: ModalityLiteral = "tabular"
    cache_dir: str = "data_cache"
    test_size: float = Field(default=0.2, gt=0.0, lt=0.9)
    val_size: float = Field(default=0.1, ge=0.0, lt=0.5)
    max_train_samples: int | None = None
    max_test_samples: int | None = None
    max_attack_samples: int = 100
    # DECISION: "real" (default) loads the public dataset from `cache_dir`, downloading on first
    # use, and RAISES if unavailable -- it never silently substitutes synthetic data. "synthetic"
    # is an explicit opt-in for unit tests, CI smoke runs and the offline dashboard demo.
    source: Literal["real", "synthetic"] = "real"
    # Train/test split and subsampling are fixed by this seed; run seeds vary only model
    # initialisation, training order and attack randomness ("fixed splits" protocol).
    split_seed: int = 0
    imbalanced: bool | None = None
    shift_dataset: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class ModelConfig(BaseModel):
    """Model architecture and training configuration."""

    name: str = "logreg"
    family: str = "sklearn"  # sklearn | xgboost | pytorch | huggingface | onnx
    epochs: int = 3
    batch_size: int = 64
    learning_rate: float = 1e-3
    hidden_dims: list[int] = Field(default_factory=lambda: [64, 32])
    n_estimators: int = 50
    max_depth: int = 4
    params: dict[str, Any] = Field(default_factory=dict)


class AttackSpec(BaseModel):
    """Single attack arm specification."""

    name: str
    family: Literal["evasion", "corruption", "shift", "poisoning"] = "evasion"
    access: Literal["white-box", "black-box", "data", "environmental"] = "black-box"
    epsilons: list[float] = Field(default_factory=lambda: [0.05, 0.1, 0.2])
    params: dict[str, Any] = Field(default_factory=dict)


class DefenceSpec(BaseModel):
    """Single defence specification."""

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class SearchConfig(BaseModel):
    """Bandit, evolutionary defence search, and self-play settings."""

    query_budget: int = 2000
    ucb_c: float = 1.414
    evo_population: int = 8
    evo_generations: int = 4
    selfplay_rounds: int = 3
    # Arena/defence-search budget; None = modality standard (image 8/255 L-inf, tabular 0.3 sigma,
    # text 20% of words). A fixed epsilon across modalities would be meaningless.
    epsilon: float | None = None
    poison_rates: list[float] = Field(default_factory=lambda: [0.01, 0.05, 0.10])
    bootstrap_n: int = 500


class ScoringConfig(BaseModel):
    """ML-Severity scoring weights and thresholds."""

    impact_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    exploitability_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    sensitivity_delta: float = Field(default=0.1, gt=0.0, le=0.3)
    fail_on: Literal["none", "low", "medium", "high", "critical"] = "high"


class OutputConfig(BaseModel):
    """Artifact and reporting paths."""

    dir: str = "outputs"
    db_path: str = "outputs/arena_results.db"
    parquet_dir: str = "outputs/parquet"
    models_dir: str = "outputs/models"
    reports_dir: str = "outputs/reports"
    mlflow_dir: str = "mlruns"
    use_mlflow: bool = True


class ArenaConfig(BaseModel):
    """Top-level ARENA experiment configuration."""

    experiment_name: str = "default"
    mode: Literal["fast", "full"] = "fast"
    device: str = "auto"
    seeds: list[int] = Field(default_factory=lambda: [42, 43, 44])
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    attacks: list[AttackSpec] = Field(default_factory=list)
    defences: list[DefenceSpec] = Field(default_factory=list)
    search: SearchConfig = Field(default_factory=SearchConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    def canonical_dict(self) -> dict[str, Any]:
        """Return JSON-serializable dict representing configuration."""
        return self.model_dump(mode="json")

    def config_hash(self) -> str:
        """Return deterministic SHA-256 prefix hash for this config."""
        return compute_config_hash(self.canonical_dict())

    def apply_fast_defaults(self) -> "ArenaConfig":
        """Clamp sample counts and schedules for fast laptop CPU execution."""
        if self.mode == "fast":
            if self.data.max_train_samples is None:
                self.data.max_train_samples = 600 if self.data.modality == "tabular" else 240
            if self.data.max_test_samples is None:
                self.data.max_test_samples = 250 if self.data.modality == "tabular" else 100
            self.data.max_attack_samples = min(self.data.max_attack_samples, 60)
            self.model.epochs = min(self.model.epochs, 3)
            self.search.query_budget = min(self.search.query_budget, 1200)
            self.search.evo_population = min(self.search.evo_population, 6)
            self.search.evo_generations = min(self.search.evo_generations, 3)
            self.search.bootstrap_n = min(self.search.bootstrap_n, 200)
        return self

    def apply_full_defaults(self) -> "ArenaConfig":
        """Apply full paper-protocol defaults (3 seeds, up to 1000 attack samples)."""
        self.mode = "full"
        if len(self.seeds) < 3:
            self.seeds = [42, 43, 44]
        self.data.max_attack_samples = min(max(self.data.max_attack_samples, 1000), 1000)
        return self


def load_config(path: str | Path, mode_override: str | None = None) -> ArenaConfig:
    """Load an ArenaConfig from a YAML file with optional fast/full override."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if mode_override in ("fast", "full"):
        raw["mode"] = mode_override
    cfg = ArenaConfig.model_validate(raw)
    if cfg.mode == "fast":
        cfg.apply_fast_defaults()
    elif mode_override == "full":
        cfg.apply_full_defaults()
    return cfg

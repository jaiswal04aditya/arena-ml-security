"""Paper experiment runner: real-data baselines, threat matrix, and pre-registered tests of H1-H6.

Every hypothesis is operationalised BEFORE running, as an effect statistic with a 95% CI and a
fixed decision rule (`arena.scoring.sensitivity.decide`): ACCEPT if the whole CI lies on the
hypothesised side of the threshold, REJECT if wholly on the other side, else INCONCLUSIVE; and
INSUFFICIENT DATA whenever fewer than 3 seeds contribute.

CIs use a hierarchical bootstrap: outer unit = runs (dataset x model x seed), inner unit = the
attacked (initially-correct) test samples of each run. Seeds vary model init, data order and
attack randomness; train/test splits are fixed (`split_seed=0`).

Operationalisations
  H1  Black-box evasion severity per modality at each modality's standard imperceptibility
      budget (image L-inf 8/255 Square; tabular 0.1 sigma Square; text <=10% words TextFooler).
      Effect = S_text - max(S_image, S_tabular) > 0.
  H2  Clean-accuracy drop from in-loop FGSM-RS adversarial training, paired per test sample.
      Effect = drop_image - drop_tabular_MLP > 0.
  H3  Images, input-preprocessing defence (bit-depth + blur). benefit_x = RA(defended, x) - RA(base, PGD)
      for x = oblivious PGD (crafted on the base model) and x = BPDA (adaptive).
      Effect = benefit_BPDA / benefit_oblivious < 0.5 ("loses most of its benefit").
  H4  Protection P(defence, threat) = (I_undefended - I_defended) / I_undefended on the impact
      scale (undefined if I_undefended < 0.1; PGD at 8/255 images, 0.3 sigma tabular), with the defence
      pipeline re-run on the poisoned data. Effect = max(P(AT, backdoor), P(spectral, PGD)) < 0.2;
      the diagonal P(AT, PGD), P(spectral, backdoor) is reported as a sanity control.
  H5  Tabular, same black-box Square attack for both models. (a) S_MLP - S_XGB > 0 at 0.05 sigma;
      (b) XGB impact under the constraint-aware attack at 0.3 sigma >= 0.5. ACCEPT needs both.
  H6  `benchmark_bandit`: per-run query reduction 1 - q_UCB / q_RR (reach-and-hold 95% of the
      exhaustive worst case). Effect = 1 - mean(q_UCB) / mean(q_RR) >= 0.40 (ratio of means:
      per-run ratios explode when round-robin happens to start on the worst arm).

DECISIONS (research-upgrade, Phase A)
* Resumable units (A6). Work is split into units keyed by (dataset, model, seed, block) plus a
  hash of the spec, mode and UNIT_VERSION. Each unit writes one JSON file atomically (temp file +
  os.replace) under <out>/units/. `resume=True` skips finished units, so an interrupt loses at most
  one unit. The SQLite/Parquet store, CSVs and hypotheses are REBUILT from the unit files at the end
  of every run, so the store never holds duplicates and tables are a pure function of the units.
  Wall-clock time per unit goes to unit_timings.csv only; deterministic tables carry no timings.
* Filters (A6): `only` takes "modality=image", "dataset=adult", "model=mlp" or a bare dataset name;
  values of one key are OR-ed, different keys AND-ed.
* H4 validity (A4, P4): a cross-family "no transfer" claim is meaningless if a defence does not stop
  its OWN threat. Diagonal controls P(AT, PGD), P(spectral, backdoor) and P(loss filter, backdoor)
  are bootstrapped per modality and pooled. A defence whose pooled diagonal CI does not lie above 0
  is marked "ineffective"; H4's verdict is then "INVALID (diagonal control failed)".
* Insufficient data (A5, P7): fewer than 3 seeds -> "INSUFFICIENT DATA" (see `decide`).
* Imbalanced data (A2): balanced accuracy and the majority-class baseline are stored with every run.
  Fast-mode tabular training uses up to 20,000 rows (bank_marketing at 4,000 rows sat near the
  majority baseline: AUC ~0.6).
* Poisoning rates (C2): backdoor at 0.1/0.5/1/5% so a "minimum rate for 50% ASR" can be computed;
  label flip at 1/5/10%. H4 keeps its pre-registered 5% backdoor. Adult reached 50% ASR at 0.1% on
  every model (censored from below), so 0.01% and 0.05% were added (one poisoned row minimum).

DECISIONS (Phase B)
* Model zoo: frozen published checkpoints (`zoo:<key>`, arena/models/zoo.py) join the matrix:
  three RobustBench CIFAR-10 models and five TextAttack text models. The CPU-trained Fashion-MNIST
  and CIFAR-10 ResNet-18 stay (they are the retrainable image targets H2-H4 need). The under-trained
  CIFAR ViT runs in full mode only. The old `distilbert` specs are replaced by the same checkpoints
  under their zoo names.
* Text attacks: TextAttack recipes (ta_textfooler, ta_bae, ta_deepwordbug) when installed, with the
  lexicon variants kept alongside as a labelled lower bound. A real recipe costs ~10-30 s per text on
  a CPU, so fast mode attacks 20 texts at epsilon 0.1 with 500 queries per text; full mode attacks
  n_attack texts at 0.1 and 0.2 with 2,000 queries per text. H1's TextFooler is the TextAttack recipe
  when available (the implementation is named in the H1 evidence).

DECISIONS (Phase D)
* `maxbandit` block (model seed 0, replay seeds 0-4): offline replay benchmark of every strategy in
  arena/search/bandit.py on the test-time arm set (+ shift arm where a real shift set exists).
  Pool 200 (100 for frozen image checkpoints; 40 texts in fast mode), 50 queries per sample, batch 32
  (8 for text, whose fast pool has 40 texts), budget = 5 round-robin sweeps (10 in full mode).
  GTSRB (CPU-trained ResNet-18) joins the matrix so image has 3 datasets.

DECISIONS (laptop fast run, exploratory)
* On the 4-core CPU laptop the fast run uses 5 seeds for tabular models; 3 seeds for the retrainable
  Fashion-MNIST ResNet-18 (H2-H4 need >= 3) and the TF-IDF text models; seed 0 only for frozen zoo
  checkpoints and the CIFAR-10/GTSRB ResNet-18s; and no adaptive seed extension
  (`--no-adaptive-seeds`). The full protocol (5 seeds everywhere, adaptive extension) is the GPU
  notebook and is the confirmatory run.
* HopSkipJump is skipped for randomised targets (EOT/smoothing): its decision-boundary search needs
  a deterministic oracle and stalled for hours on one unit.
* The RobustBench "Standard" WRN-28-10 costs ~7x a ResNet-18 forward pass on this CPU (85 vs 13
  ms/image, 2 threads), about 20 h of units, so the laptop queue runs it last, after an interim
  export; the order changes wall-clock time only, never a unit's result.

DECISIONS (added after the interim export)
* `load_units` reads only units whose key matches the current code, and raises on duplicates: an early
  interim export had pooled 25 superseded units (old backdoor grid, old bandit protocol) with new ones.
* `trigger_control`, secondary (post hoc): ASR of the backdoor trigger on the CLEAN model. Reason: on
  Bank Marketing the ASR barely depended on the poisoning rate, so raw ASR overstates the poisoning.
  Registered statistics (H4) and severity still use raw ASR; the correction is reported next to them.

* HopSkipJump reproducibility: ART draws HSJ starting points from an unseeded generator, so HSJ rows, and
  the bandit / replay / fidelity units that contain an HSJ arm, of the laptop fast run are valid samples
  but not bit-reproducible. The adapter now seeds it. Those units were NOT recomputed (most of the run's
  cost); the confirmatory full run uses the seeded version. In the two-run check (Adult, logistic regression) nothing else differed.

KNOWN LIMITATIONS (printed with the results): text attacks are lexicon-based TextFooler/
DeepWordBug variants with TF-IDF similarity unless TextAttack is installed (see the `text_attack_impl`
column), so text severities are lower bounds; CPU schedules under-train image models relative to
published figures (the gap is reported per row).
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from arena.attacks import AttackBudget, get_attack
from arena.constraint_study import caa_unavailable
from arena.core.config import (
    DataConfig,
    ModelConfig,
    collect_library_versions,
    compute_config_hash,
    set_global_seed,
)
from arena.core.results_store import ResultsStore
from arena.data import load_dataset, select_attack_subset
from arena.defences import compose_defences
from arena.models import train_model
from arena.scanner import evaluate_attack_portfolio, persist_findings
from arena.scoring.sensitivity import decide, hierarchical_bootstrap
from arena.search import benchmark_bandit

UNIT_VERSION = "v2.0"
IMG_EPS = 8 / 255
POISON_RATES = {"backdoor": [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05], "label_flip": [0.01, 0.05, 0.10]}
# Images keep C2's four rates: each rate retrains a CNN, and the extra low rates exist for tabular/text
# models, which reach 50% ASR at 0.1%.
IMAGE_BACKDOOR_RATES = [0.001, 0.005, 0.01, 0.05]
# Code versions of blocks whose logic changed after units were first written (part of the unit key).
BLOCK_VERSION = {"bandit": "v2", "maxbandit": "v1", "fidelity": "v1", "constraints": "v1", "caa": "v1"}
# Phase E defended variants (model zoo for scan fidelity): (dataset, model) -> defences.
FIDELITY_DEFENCES = {("fashion_mnist", "resnet18"): ["adversarial_training", "input_preprocessing", "randomized_smoothing"],
                     ("cifar10", "resnet18"): ["adversarial_training"],
                     ("adult", "mlp"): ["adversarial_training", "randomized_smoothing"]}
# Published clean-accuracy references (gap reported, not hidden). (value, source). Sources marked VERIFY
# are literature values recalled, not read from a file in this session; check before camera-ready.
# Bank/fraud use macro-F1 with our own rebalancing: no comparable published figure, so none is given.
PUBLISHED_REF: dict[tuple[str, str], tuple[float, str]] = {
    ("adult", "logreg"): (0.85, "VERIFY: typical Adult LR accuracy (e.g. Kohavi 1996 reports 84-86% for standard learners)"),
    ("adult", "xgboost"): (0.87, "VERIFY: Gorishniy et al. 2021 (Revisiting DL for tabular data), XGBoost on Adult"),
    ("adult", "mlp"): (0.85, "VERIFY: Gorishniy et al. 2021, MLP on Adult"),
    ("fashion_mnist", "resnet18"): (0.93, "VERIFY: Xiao et al. 2017 benchmark, deep CNN baselines ~0.93"),
    ("cifar10", "resnet18"): (0.93, "VERIFY: standard full-schedule ResNet-18 on CIFAR-10 (>=0.93)"),
    ("cifar10", "small_vit"): (0.80, "VERIFY: small ViT trained from scratch on CIFAR-10 (~0.80)"),
    ("imdb", "tfidf_logreg"): (0.89, "VERIFY: Maas et al. 2011 bag-of-words baselines ~0.88-0.89"),
    ("ag_news", "tfidf_logreg"): (0.92, "VERIFY: Zhang et al. 2015, BoW TF-IDF + multinomial LR 0.9236"),
    ("sst2", "tfidf_logreg"): (0.80, "VERIFY: bag-of-words baselines on SST-2 ~0.80"),
}
try:
    from arena.models.zoo import ZOO as _ZOO

    PUBLISHED_REF.update({(z["dataset"], f"zoo:{k}"): (z["published_clean"], z["source"]) for k, z in _ZOO.items()})
except Exception:  # noqa: BLE001 - zoo metadata is static; import failure only drops references
    pass
PUBLISHED = {k: v[0] for k, v in PUBLISHED_REF.items()}


def matrix(mode: str) -> list[dict[str, Any]]:
    """Experiment matrix. fast = CPU-hours scale; full = paper protocol (1000 attacked samples)."""
    f = mode == "fast"
    tab = {"n_tr": 20000 if f else None, "n_te": 1000 if f else 4000, "epochs": 20, "lr": 1e-3, "bs": 128}
    img = {"n_te": 1000 if f else 10000, "lr": 1e-3, "bs": 128}
    txt = {"n_tr": 5000 if f else 25000, "n_te": 500 if f else 5000}
    hf = {"n_tr": 10, "n_te": 200 if f else 1000}
    return [
        {"modality": "tabular", "dataset": "adult", "model": "logreg", **tab},
        {"modality": "tabular", "dataset": "adult", "model": "xgboost", **tab},
        {"modality": "tabular", "dataset": "adult", "model": "mlp", **tab},
        {"modality": "tabular", "dataset": "credit_fraud", "model": "xgboost", **tab},
        {"modality": "tabular", "dataset": "bank_marketing", "model": "rf", **tab},
        {"modality": "tabular", "dataset": "bank_marketing", "model": "mlp", **tab},
        {"modality": "image", "dataset": "fashion_mnist", "model": "resnet18", **img,
         "n_tr": 10000 if f else None, "epochs": 4 if f else 15},
        {"modality": "image", "dataset": "cifar10", "model": "resnet18", **img,
         "n_tr": 10000 if f else None, "epochs": 8 if f else 30},
        {"modality": "image", "dataset": "gtsrb", "model": "resnet18", **img,
         "n_tr": 10000 if f else None, "epochs": 4 if f else 15},
        *([] if f else [{"modality": "image", "dataset": "cifar10", "model": "small_vit", **img,
                         "n_tr": None, "epochs": 30}]),
        *[{"modality": "image", "dataset": "cifar10", "model": f"zoo:{k}", **img, "n_tr": 10}
          for k in ("rb_standard", "rb_wong2020fast", "rb_sehwag2021_r18")],
        {"modality": "text", "dataset": "imdb", "model": "tfidf_logreg", **txt},
        {"modality": "text", "dataset": "ag_news", "model": "tfidf_logreg", **txt},
        *[{"modality": "text", "dataset": d, "model": f"zoo:{k}", **hf}
          for k, d in (("ta_bert_imdb", "imdb"), ("ta_distilbert_imdb", "imdb"), ("ta_bert_sst2", "sst2"),
                       ("ta_bert_ag_news", "ag_news"), ("ta_distilbert_ag_news", "ag_news"))],
    ]


def textattack_available() -> bool:
    try:
        import textattack  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def attacks_for(modality: str) -> list[str]:
    if modality == "text":
        ta = ["ta_textfooler", "ta_bae", "ta_deepwordbug"] if textattack_available() else []
        return ta + ["textfooler", "deepwordbug", "corruption_suite", "distribution_shift", "label_flip", "backdoor"]
    return ["fgsm", "pgd", "square", "hopskipjump", "corruption_suite", "distribution_shift", "label_flip", "backdoor"]


def epsilons_for(attack: str, modality: str, mode: str = "fast") -> list[float]:
    if attack.startswith("ta_"):
        return [0.1] if mode == "fast" else [0.1, 0.2]
    fam = get_attack(attack).family
    if fam == "poisoning":
        return IMAGE_BACKDOOR_RATES if (attack == "backdoor" and modality == "image") else POISON_RATES[attack]
    if fam == "shift":
        return [0.0]
    if fam == "corruption":
        return [0.1, 0.25]
    return {"image": [IMG_EPS, 2 * IMG_EPS], "tabular": [0.1, 0.3], "text": [0.1, 0.2]}[modality]


def expected_findings(attack: str, modality: str, applicable: bool, mode: str = "fast") -> int:
    """Rows one attack unit must produce: one per epsilon, or one not-applicable row."""
    return len(epsilons_for(attack, modality, mode)) if applicable else 1


def blocks_for(spec: dict[str, Any], seed: int, mode: str = "fast") -> list[str]:
    mod, m = spec["modality"], spec["model"]
    b = ["train"] + [f"atk:{a}" for a in attacks_for(mod)]
    if not m.startswith("zoo:"):
        b.append("trigger_control")
    if (mod == "image" and m == "resnet18") or (mod == "tabular" and m == "mlp"):
        b.append("h2h4")
    if mod == "image" and m == "resnet18":
        b.append("h3")
    if mod == "tabular" and m in ("xgboost", "mlp"):
        b.append("h5")
    if mod in ("tabular", "image") and seed == 0:
        b.append("bandit")
    if seed == 0:
        b.append("maxbandit")
    # The full run repeats the scan study on every seed; the laptop run could not afford that.
    if seed == 0 or mode == "full" or (mod == "tabular" and seed in (1, 2)):
        b.append("fidelity")
    if mod == "tabular":
        b.append("constraints")
        if m == "mlp" and caa_unavailable() == "":
            b.append("caa")
    if seed == 0 or mode == "full":
        b += [f"fidelity:{d}" for d in FIDELITY_DEFENCES.get((spec["dataset"], m), [])]
    return b


def _sev_values(success: np.ndarray | list | None, attack: str) -> np.ndarray | None:
    """Per-sample severity contributions: mean equals S = 10 (0.7 I + 0.3 E) for that run."""
    if success is None or len(success) == 0:
        return None
    a = get_attack(attack)
    e = (a.k_score + a.c_score + a.v_score) / 3.0
    return 10.0 * (0.7 * np.asarray(success, float) + 0.3 * e)


def _robust(target, X, y) -> np.ndarray:
    return (target.predict(X) == y).astype(float)


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


class UnitStore:
    """One atomically-written JSON file per finished unit."""

    def __init__(self, out: Path) -> None:
        self.dir = out / "units"
        self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(spec: dict, mode: str, seed: int, block: str) -> str:
        cfg = {"spec": spec, "mode": mode, "seed": seed, "v": UNIT_VERSION}
        # Block parameters are part of the key, so changing a grid never reuses a stale unit.
        if block == "atk:backdoor":
            cfg["rates"] = epsilons_for("backdoor", spec["modality"], mode)
        if block.split(":")[0] in BLOCK_VERSION:
            cfg["block_version"] = BLOCK_VERSION[block.split(":")[0]]
        h = compute_config_hash(cfg)[:10]
        # ':' is illegal in Windows file names (zoo:... models, atk:... blocks).
        return f"{spec['dataset']}__{spec['model']}__s{seed}__{block}__{h}".replace(":", "-")

    def path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def done(self, key: str) -> bool:
        return self.path(key).exists()

    def load(self, key: str) -> dict[str, Any]:
        return json.loads(self.path(key).read_text(encoding="utf-8"))

    def save(self, key: str, payload: dict[str, Any]) -> None:
        tmp = self.path(key).with_suffix(".tmp")
        tmp.write_text(json.dumps(_jsonable(payload), default=str), encoding="utf-8")
        os.replace(tmp, self.path(key))


def load_units(run: str | Path, block: str | None = None) -> list[dict[str, Any]]:
    """Current units of a run. A unit written under an older config/block version keeps its old key and is
    skipped; two current units for the same (dataset, model, seed, block) are an error, never pooled."""
    units: dict[tuple, dict[str, Any]] = {}
    stale = 0
    for p in sorted((Path(run) / "units").glob("*.json")):
        u = json.loads(p.read_text(encoding="utf-8"))
        if block is not None and u["block"] != block:
            continue
        if p.stem != UnitStore.key(u["spec"], u["mode"], u["seed"], u["block"]):
            stale += 1
            continue
        k = (u["mode"], u["spec"]["dataset"], u["spec"]["model"], u["seed"], u["block"])
        if k in units:
            raise ValueError(f"Duplicate units for {k} in {run}/units: remove the outdated one.")
        units[k] = u
    if stale:
        print(f"[units] ignored {stale} superseded unit file(s) in {run}/units", flush=True)
    return list(units.values())


class _Ctx:
    """Lazily loads the dataset, trains the target and selects the attack pool for one run."""

    def __init__(self, spec: dict, seed: int, mode: str, n_attack: int, device: str, source: str) -> None:
        self.spec, self.seed, self.mode, self.n_attack, self.device, self.source = spec, seed, mode, n_attack, device, source
        self._ds = self._target = self._pool = None
        self.partial: Path | None = None  # mid-block checkpoint of the unit being run
        self.mcfg = ModelConfig(name=spec["model"], epochs=spec.get("epochs", 3), learning_rate=spec.get("lr", 1e-3),
                                batch_size=spec.get("bs", 64), hidden_dims=[128, 64], n_estimators=200, max_depth=6)

    @property
    def ds(self):
        if self._ds is None:
            s = self.spec
            self._ds = load_dataset(DataConfig(name=s["dataset"], modality=s["modality"], source=self.source,
                                               max_train_samples=s["n_tr"], max_test_samples=s["n_te"]), seed=self.seed)
        return self._ds

    @property
    def target(self):
        if self._target is None:
            set_global_seed(self.seed)
            t0 = time.perf_counter()
            self._target = train_model(self.ds, self.mcfg, seed=self.seed, device=self.device)
            self.train_seconds = time.perf_counter() - t0
        return self._target

    @property
    def pool(self):
        if self._pool is None:
            self._pool = select_attack_subset(self.target, self.ds.X_test, self.ds.y_test,
                                              max_samples=self.n_attack, seed=self.seed)[:2]
        return self._pool


def _collect(key: str, data: Any, seeds: list[int]) -> dict[str, Any]:
    return {"key": key, "seeds": seeds, "data": np.asarray(data, float)}


def _blk_train(c: _Ctx) -> dict[str, Any]:
    from arena.core.runner import compute_metrics, evaluate_target

    ds, t = c.ds, c.target
    clean = evaluate_target(t, ds.X_test, ds.y_test, ds.primary_metric)
    maj = np.full(len(ds.y_test), int(np.bincount(np.asarray(ds.y_train, int)).argmax()))
    base = compute_metrics(ds.y_test, maj, ds.primary_metric)
    row = {"modality": c.spec["modality"], "dataset": c.spec["dataset"], "model": c.spec["model"], "seed": c.seed,
           "source": ds.metadata.get("source"), "primary_metric": ds.primary_metric,
           "clean_primary": clean["primary"], "clean_accuracy": clean["accuracy"],
           "balanced_accuracy": clean["balanced_accuracy"], "macro_f1": clean["macro_f1"],
           "majority_primary": base["primary"], "majority_balanced_accuracy": base["balanced_accuracy"],
           "decision_threshold": t.metadata.get("decision_threshold"),
           "n_train": len(ds.y_train), "n_test": len(ds.y_test),
           "latency_ms": clean["latency_ms_per_sample"], "train_seconds": getattr(c, "train_seconds", None)}
    mod, d, m = c.spec["modality"], c.spec["dataset"], c.spec["model"]
    return {"row": row, "collect": [_collect(f"clean|{mod}|{d}|{m}", _robust(t, ds.X_test, ds.y_test), [c.seed])]}


def _blk_attack(c: _Ctx, name: str) -> dict[str, Any]:
    mod, t = c.spec["modality"], c.target
    frozen = bool(t.metadata.get("frozen"))
    n, per_q = (min(c.n_attack, 50) if frozen else c.n_attack), (30 if frozen else 100)
    if name.startswith("ta_"):
        n, per_q = (20, 500) if c.mode == "fast" else (c.n_attack, 2000)
    findings = evaluate_attack_portfolio(
        t, c.ds, attacks=[name], epsilons=epsilons_for(name, mod, c.mode), max_queries=per_q * n,
        seed=c.seed, device=c.device, model_config=c.mcfg, n_samples=n)
    for f in findings:
        f.update(modality=mod, dataset=c.spec["dataset"], model=c.spec["model"], seed=c.seed)
    col = []
    h1_attack, h1_eps = (("ta_textfooler" if textattack_available() else "textfooler", 0.1) if mod == "text"
                         else ("square", IMG_EPS if mod == "image" else 0.1))
    if name == h1_attack:
        h1 = next((f for f in findings if f["status"] == "ok" and abs((f["epsilon"] or 0) - h1_eps) < 1e-9), None)
        if h1 and _sev_values(h1["per_sample_success"], h1_attack) is not None:
            col.append(_collect(f"h1|{mod}", _sev_values(h1["per_sample_success"], h1_attack), [c.seed]))
    return {"findings": findings, "collect": col}


def _blk_h2h4(c: _Ctx) -> dict[str, Any]:
    from arena.defences import AdversarialTrainingDefence

    mod, ds, t, seed, dev = c.spec["modality"], c.ds, c.target, c.seed, c.device
    X_pool, y_pool = c.pool
    at_eps = IMG_EPS if mod == "image" else 0.1
    at = AdversarialTrainingDefence(epsilon=at_eps).apply(t, ds, seed=seed, device=dev)
    correct = _robust(t, ds.X_test, ds.y_test)
    col = [_collect(f"h2|{mod}", correct - _robust(at, ds.X_test, ds.y_test), [seed])]
    # H4 needs a non-trivial undefended impact: tabular at 0.3 sigma (0.1 sigma flips ~2%).
    b_pgd = AttackBudget(epsilon=IMG_EPS if mod == "image" else 0.3, steps=10, max_queries=10**9, seed=seed, n_samples=c.n_attack)
    b_bd = AttackBudget(epsilon=0.05, seed=seed, extra={"device": dev})  # victim config from metadata
    defs = {"none": t, "at": at,
            "spectral": compose_defences(["spectral_signatures"], t, ds, seed=seed, device=dev),
            "loss_filter": compose_defences(["loss_poison_filter"], t, ds, seed=seed, device=dev)}
    imp = {}
    for lab, tgt in defs.items():
        imp[("pgd", lab)] = 1 - get_attack("pgd").run(tgt, ds, b_pgd, X_eval=X_pool, y_eval=y_pool).robust_metric
        imp[("bd", lab)] = get_attack("backdoor").run(tgt, ds, b_bd).attack_success_rate

    # Protection undefined (NaN) when the undefended impact is < 0.1: ratios of noise.
    def prot(thr: str, d: str) -> float:  # rounded: 1 - 0.9 is 0.0999... in floating point
        base = round(imp[(thr, "none")], 9)
        return (base - round(imp[(thr, d)], 9)) / base if base >= 0.1 else np.nan

    p4 = [prot("bd", "at"), prot("pgd", "spectral"), prot("pgd", "at"), prot("bd", "spectral"), prot("bd", "loss_filter")]
    extra = {"at_clean_accuracy": float(_robust(at, ds.X_test, ds.y_test).mean()),
             "h4": {"impacts": {f"{k[0]}|{k[1]}": round(v, 4) for k, v in imp.items()},
                    "P_at_backdoor": p4[0], "P_spectral_pgd": p4[1], "P_at_pgd": p4[2],
                    "P_spectral_backdoor": p4[3], "P_loss_filter_backdoor": p4[4]}}
    col.append(_collect(f"h4|{mod}", np.array([p4]), [seed]))
    return {"collect": col, "extra": extra}


def _blk_h3(c: _Ctx) -> dict[str, Any]:
    ds, t, seed = c.ds, c.target, c.seed
    X_pool, y_pool = c.pool
    b = AttackBudget(epsilon=IMG_EPS, steps=15, max_queries=10**9, seed=seed, n_samples=c.n_attack)
    base_res = get_attack("pgd").run(t, ds, b, X_eval=X_pool, y_eval=y_pool)
    prep = compose_defences(["input_preprocessing"], t, ds, seed=seed, device=c.device)
    x_adv = base_res.X_adv.astype(np.float32)
    adaptive = get_attack("bpda_adaptive").run(prep, ds, b, X_eval=X_pool, y_eval=y_pool)
    arr = np.c_[_robust(t, x_adv, y_pool), _robust(prep, x_adv, y_pool), _robust(prep, adaptive.X_adv.astype(np.float32), y_pool)]
    return {"collect": [_collect("h3", arr, [seed])]}


def _blk_h5(c: _Ctx) -> dict[str, Any]:
    X_pool, y_pool = c.pool
    col = []
    for e, tag in ((0.05, "small"), (0.3, "large")):
        r = get_attack("square").run(c.target, c.ds, AttackBudget(epsilon=e, max_queries=100 * c.n_attack, seed=c.seed,
                                                                   n_samples=c.n_attack), X_eval=X_pool, y_eval=y_pool)
        col.append(_collect(f"h5|{c.spec['model']}|{tag}", r.per_sample_success, [c.seed]))
    return {"collect": col}


def _blk_bandit(c: _Ctx) -> dict[str, Any]:
    n = c.n_attack
    bm = benchmark_bandit(c.target, c.ds, seeds=list(range(5)), query_budget=40 * n * 14,
                          n_pool=min(n, 200), queries_per_sample=50, checkpoint=c.partial)
    rows = [[r["ucb_queries"], r["rr_queries"]] for r in bm["runs"]]
    return {"collect": [_collect("h6", rows, [r["seed"] for r in bm["runs"]])], "extra": {"bandit": bm}}


def maxbandit_arms(modality: str, frozen: bool, has_shift: bool) -> list:
    """Phase D arm set: test-time attacks x epsilons (+ the real shift set). See search/bandit.py."""
    from arena.search.bandit import BanditArm, default_arms_for_modality

    if modality == "text":
        arms = [BanditArm(a, e) for a, eps in (("ta_textfooler", [0.1]), ("ta_deepwordbug", [0.1, 0.2]),
                                               ("textfooler", [0.1, 0.2]), ("deepwordbug", [0.1, 0.2]),
                                               ("corruption_suite", [0.15, 0.3])) for e in eps]
        if not textattack_available():
            arms = [a for a in arms if not a.attack_name.startswith("ta_")]
    else:
        arms = default_arms_for_modality(modality)
        if frozen:  # zoo checkpoints have no real training set to fit a transfer surrogate on
            arms = [a for a in arms if a.attack_name != "transfer"]
    if has_shift:
        arms.append(BanditArm("distribution_shift", 0.0))
    return arms


def _blk_maxbandit(c: _Ctx) -> dict[str, Any]:
    """Phase D: replay benchmark of all strategies x 5 seeds on one target (model seed 0)."""
    from arena.search.bandit import build_replay_table, replay_benchmark

    mod, frozen = c.spec["modality"], bool(c.target.metadata.get("frozen"))
    n_pool = {"text": 40 if c.mode == "fast" else 200, "image": 100 if frozen else 200}.get(mod, 200)
    arms = maxbandit_arms(mod, frozen, c.ds.X_shift is not None)
    table = build_replay_table(c.target, c.ds, arms, n_pool=n_pool, queries_per_sample=50, seed=c.seed)
    bm = replay_benchmark(table, seeds=[0, 1, 2, 3, 4], batch_size=32 if mod != "text" else 8,
                          pulls_per_arm=5 if c.mode == "fast" else 10)
    for a in table["arms"]:  # 0/1 outcomes stored compactly; Phase E replays scans from them
        a["success"] = [int(v) for v in a["success"]]
    return {"extra": {"maxbandit": bm, "replay_table": table}}


def _blk_fidelity(c: _Ctx, defence: str | None = None) -> dict[str, Any]:
    """Phase E: reference evaluation + cheap-scan replay table for one model of the fidelity zoo."""
    from arena.fidelity import fidelity_unit

    target = c.target if defence is None else compose_defences([defence], c.target, c.ds, seed=c.seed, device=c.device)
    mod = c.spec["modality"]
    n_pool = {"tabular": 200, "image": 100 if c.mode == "fast" else 500, "text": 20 if c.mode == "fast" else 100}[mod]
    model_id = f"{c.spec['dataset']}/{c.spec['model']}" + (f"+{defence}" if defence else "") + f"/s{c.seed}"
    return {"model_id": model_id, "extra": {"fidelity": fidelity_unit(target, c.ds, c.mode, c.seed, n_pool,
                                                                     textattack_available())}}


def _blk_constraints(c: _Ctx, caa: bool = False) -> dict[str, Any]:
    """Constraints on/off, ART with and without constraints (and CAA) on the same rows, epsilons and query caps."""
    from arena import constraint_study as cs

    X, y, _ = select_attack_subset(c.target, c.ds.X_test, c.ds.y_test, max_samples=100 if c.mode == "fast" else 200, seed=c.seed)
    run = cs.caa_unit if caa else cs.constraint_unit
    return {"extra": {"records": run(c.target, c.ds, X, y, c.seed, cs.EPSILONS, cs.QUERY_CAPS)}}


def _blk_trigger_control(c: _Ctx) -> dict[str, Any]:
    from arena.attacks.poisoning import triggered_asr

    return {"trigger_control": {**{k: c.spec[k] for k in ("modality", "dataset", "model")}, "seed": c.seed,
                                "trigger_only_asr": triggered_asr(c.target, c.ds)}}


def _run_block(c: _Ctx, block: str) -> dict[str, Any]:
    if block == "train":
        return _blk_train(c)
    if block.startswith("atk:"):
        return _blk_attack(c, block[4:])
    if block.startswith("fidelity"):
        return _blk_fidelity(c, block.split(":", 1)[1] if ":" in block else None)
    if block in ("constraints", "caa"):
        return _blk_constraints(c, caa=block == "caa")
    return {"h2h4": _blk_h2h4, "h3": _blk_h3, "h5": _blk_h5, "bandit": _blk_bandit, "maxbandit": _blk_maxbandit,
            "trigger_control": _blk_trigger_control}[block](c)


def _parse_only(only: list[str] | None) -> dict[str, set[str]]:
    flt: dict[str, set[str]] = defaultdict(set)
    for item in only or []:
        k, v = item.split("=", 1) if "=" in item else ("dataset", item)
        if k not in ("modality", "dataset", "model"):
            raise ValueError(f"--only key must be modality, dataset or model (got {k!r})")
        flt[k].add(v)
    return flt


def select_specs(mode: str, only: list[str] | None) -> list[dict[str, Any]]:
    flt = _parse_only(only)
    return [s for s in matrix(mode) if all(s[k] in vals for k, vals in flt.items())]


# F2: hypotheses whose CI may straddle the threshold get extra seeds for the specs (and only the blocks)
# that feed them. H1 (every spec) and H6-H8 (replay seeds) are not extended.
HYP_EXTEND = {"H2": ({("image", "resnet18"), ("tabular", "mlp")}, ["h2h4"]),
              "H3": ({("image", "resnet18")}, ["h3"]),
              "H4": ({("image", "resnet18"), ("tabular", "mlp")}, ["h2h4"]),
              "H5a": ({("tabular", "xgboost"), ("tabular", "mlp")}, ["h5"]),
              "H5b": ({("tabular", "xgboost"), ("tabular", "mlp")}, ["h5"])}


def _run_units(store: UnitStore, specs: list[dict], seeds: list[int], mode: str, n_attack: int, device: str,
               resume: bool, source: str, only_blocks: list[str] | None = None) -> tuple[list[str], list[dict]]:
    keys, skipped = [], []
    for spec in specs:
        tag0 = f"{spec['dataset']}/{spec['model']}"
        for seed in seeds:
            blocks = [b for b in blocks_for(spec, seed, mode)
                      if only_blocks is None or b.split(":")[0] in only_blocks or b in only_blocks or b == "train"]
            ukeys = {b: UnitStore.key(spec, mode, seed, b) for b in blocks}
            keys += ukeys.values()
            todo = [b for b in blocks if not (resume and store.done(ukeys[b]))]
            if not todo:
                print(f"[resume] {tag0}/s{seed}: all {len(blocks)} units done", flush=True)
                continue
            ctx = _Ctx(spec, seed, mode, n_attack, device, source)
            try:
                for b in todo:
                    # shortcut: only the bandit block checkpoints; a resumed unit's `seconds` covers the last session only.
                    ctx.partial = store.path(ukeys[b]).with_suffix(".partial")
                    if not resume:
                        ctx.partial.unlink(missing_ok=True)
                    t0 = time.perf_counter()
                    payload = _run_block(ctx, b)
                    payload.update(block=b, spec=spec, seed=seed, mode=mode, seconds=round(time.perf_counter() - t0, 3))
                    store.save(ukeys[b], payload)
                    ctx.partial.unlink(missing_ok=True)
                    print(f"[unit] {tag0}/s{seed}/{b}: {payload['seconds']:.1f}s", flush=True)
            except RuntimeError as exc:  # real dataset unavailable -> recorded, never substituted
                skipped.append({"run": tag0, "reason": str(exc)[:300]})
                print(f"[skip] {tag0}: {str(exc)[:120]}", flush=True)
                break
    return keys, skipped


def run_paper(mode: str = "fast", out_dir: str | Path = "outputs/paper_v2", seeds: list[int] | None = None,
              only: list[str] | None = None, device: str = "cpu", resume: bool = False,
              source: str = "real", specs: list[dict[str, Any]] | None = None,
              adaptive_seeds: bool = True, seed_cap: int | None = None, blocks: list[str] | None = None) -> dict[str, Any]:
    """Run (or resume) the matrix unit by unit, rebuild the store from the units, and test H1-H8.

    `source="synthetic"` and `specs` exist for offline tests only; the paper uses real data.
    Adaptive seeds (F2): an INCONCLUSIVE H2-H5 gets 2 more seeds for its specs and blocks, repeatedly,
    up to `seed_cap` (7 in fast mode, 9 in full); every extension is logged in hypotheses.json.
    `blocks` computes only those blocks (e.g. ["fidelity", "constraints"]) and exports nothing, so the
    important ones can run first, or in parallel processes; `export_only` rebuilds the tables afterwards.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(seeds or [0, 1, 2, 3, 4])
    n_attack = 100 if mode == "fast" else 1000
    store = UnitStore(out)
    specs = specs if specs is not None else select_specs(mode, only)
    keys, skipped = _run_units(store, specs, seeds, mode, n_attack, device, resume, source, only_blocks=blocks)
    if blocks is not None:  # tables built from some of the blocks would overwrite the complete ones
        print(f"[units] {len(keys)} unit(s) requested; run with --export-only to rebuild the tables", flush=True)
        return {"units": len(keys), "skipped": skipped}
    payload = export(out, mode, seeds, [store.load(k) for k in dict.fromkeys(keys) if store.done(k)], skipped)
    cap = seed_cap or (7 if mode == "fast" else 9)
    extensions: list[dict[str, Any]] = []
    while adaptive_seeds:
        todo = [h["id"] for h in payload["hypotheses"] if h["id"] in HYP_EXTEND and h["verdict"] == "INCONCLUSIVE"]
        used = max(seeds + [s for e in extensions for s in e["seeds"]])
        if not todo or used + 1 >= cap:
            if todo:
                extensions.append({"hypotheses": todo, "seeds": [], "note": f"seed cap {cap} reached"})
            break
        new = list(range(used + 1, min(used + 3, cap)))
        ext_specs = [s for s in specs if any((s["modality"], s["model"]) in HYP_EXTEND[h][0] for h in todo)]
        blocks = sorted({b for h in todo for b in HYP_EXTEND[h][1]})
        print(f"[F2] {todo} INCONCLUSIVE: seeds {new} for {len(ext_specs)} specs, blocks {blocks}", flush=True)
        k2, sk2 = _run_units(store, ext_specs, new, mode, n_attack, device, True, source, only_blocks=blocks)
        keys += k2
        skipped += sk2
        extensions.append({"hypotheses": todo, "seeds": new, "specs": [f"{s['dataset']}/{s['model']}" for s in ext_specs],
                           "blocks": blocks})
        payload = export(out, mode, seeds, [store.load(k) for k in dict.fromkeys(keys) if store.done(k)], skipped,
                         extensions=extensions)
    if extensions and not payload.get("seed_extensions"):
        payload = export(out, mode, seeds, [store.load(k) for k in dict.fromkeys(keys) if store.done(k)], skipped,
                         extensions=extensions)
    return payload


def export_only(out_dir: str | Path, mode: str = "fast") -> dict[str, Any]:
    """Rebuild every table, figure and hypothesis from ALL unit files in <out>/units (no computation).

    Used after chunked runs (e.g. by modality, or with different seed lists per modality), whose
    per-chunk exports only see their own units. Seeds are reported as found in the units.
    """
    out = Path(out_dir)
    units = [u for u in load_units(out) if u["mode"] == mode]
    prev = out / "hypotheses.json"
    old = json.loads(prev.read_text(encoding="utf-8")) if prev.exists() else {}
    seeds = sorted({u["seed"] for u in units})
    # Nothing is computed here, so the versions that produced the units stay on record, not this machine's.
    return export(out, mode, seeds, units, [], extensions=old.get("seed_extensions", []),
                  libs=old.get("library_versions"))


def _rebuild_store(out: Path, units: list[dict[str, Any]], libs: dict[str, str]) -> None:
    """The SQLite/Parquet store is derived data: rebuilt from the unit files on every export."""
    for p in (out / "paper_results.db",):
        p.unlink(missing_ok=True)
    shutil.rmtree(out / "parquet", ignore_errors=True)
    rs = ResultsStore(str(out / "paper_results.db"), str(out / "parquet"))
    for u in units:
        s, seed = u["spec"], u["seed"]
        cfg_hash = compute_config_hash({"spec": s, "mode": u["mode"], "seed": seed})
        run_id = f"paper_{s['dataset']}_{s['model']}_s{seed}"
        if u["block"] == "train":
            r = u["row"]
            rs.log_run(run_id=run_id, config_hash=cfg_hash, experiment_name="paper_v2", stage="experiment",
                       mode=u["mode"], modality=r["modality"], dataset=r["dataset"], model_name=r["model"], seed=seed,
                       primary_metric=r["primary_metric"], clean_score=r["clean_primary"],
                       clean_accuracy=r["clean_accuracy"], macro_f1=r["macro_f1"], latency_ms=r["latency_ms"] or 0.0,
                       config_dict={"spec": s, "mode": u["mode"], "seed": seed, "source": r["source"]},
                       library_versions=libs, sync_parquet=False)
        if u.get("findings"):
            persist_findings(rs, run_id=run_id, config_hash=cfg_hash, modality=s["modality"], dataset_name=s["dataset"],
                             model_name=s["model"], seed=seed, findings=u["findings"], lib_versions=libs)
    rs.sync_all_parquet()


class _Collector:
    """Per-run arrays per hypothesis key (outer bootstrap unit) and the seeds behind them."""

    def __init__(self, units: list[dict[str, Any]]) -> None:
        self.g: dict[str, list[np.ndarray]] = defaultdict(list)
        self.seeds: dict[str, set] = defaultdict(set)
        for u in units:
            for c in u.get("collect", []):
                a = np.asarray(c["data"], float)
                if a.size:
                    self.g[c["key"]].append(a)
                    self.seeds[c["key"]].update(c["seeds"])

    def get(self, *keys: str) -> dict[str, list[np.ndarray]] | None:
        return {k: self.g[k] for k in keys} if all(k in self.g for k in keys) else None

    def n_seeds(self, *keys: str) -> int:
        return min((len(self.seeds[k]) for k in keys if k in self.seeds), default=0)

    @staticmethod
    def n_finite(runs: list[np.ndarray], cols: list[int]) -> int:
        """Runs whose per-run statistic is defined (any finite value among `cols`)."""
        return sum(bool(np.isfinite(np.asarray(a, float).reshape(-1, np.shape(a)[-1])[:, cols]).any()) for a in runs)


DIAGONALS = [("adversarial_training", "pgd", 2), ("spectral_signatures", "backdoor", 3),
             ("loss_poison_filter", "backdoor", 4)]


def defence_sanity(col: _Collector) -> list[dict[str, Any]]:
    """A4: on-diagonal protection of each defence against its own threat, per modality and pooled."""
    h4 = {k: v for k, v in col.g.items() if k.startswith("h4|")}
    groups = {k.split("|")[1]: v for k, v in h4.items()}
    if h4:
        groups["pooled"] = [a for v in h4.values() for a in v]
    rows = []
    for scope, runs in groups.items():
        for name, threat, j in DIAGONALS:
            n_def = _Collector.n_finite(runs, [j])
            ci = hierarchical_bootstrap({"h4": runs}, lambda m, j=j: m["h4"][j])
            ok = bool(np.isfinite(ci["ci_low"]) and ci["ci_low"] > 0)
            status = "insufficient data" if n_def < 3 else "effective" if ok else "ineffective"
            rows.append({"scope": scope, "defence": name, "own_threat": threat, "protection": ci["estimate"],
                         "ci_low": ci["ci_low"], "ci_high": ci["ci_high"], "n_runs": len(runs), "n_defined": n_def,
                         "status": status, "unit": ci["unit"]})
    return rows


def _h1_text_source(units: list[dict[str, Any]]) -> str:
    """Which text attack H1's stored data came from. The machine that rebuilds the tables may lack TextAttack."""
    blocks = {u["block"] for u in units if any(c["key"] == "h1|text" for c in u.get("collect", []))}
    names = [label for block, label in (("atk:ta_textfooler", "TextAttack TextFooler"),
                                        ("atk:textfooler", "lexicon TextFooler (lower bound)")) if block in blocks]
    return " and ".join(names) or "TextFooler"


def _hypotheses(col: _Collector, sanity: list[dict[str, Any]], units: list[dict[str, Any]] | None = None,
                fidelity: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    from arena.scoring.sensitivity import bootstrap_p, h6_secondary, holm, wilcoxon_less

    units, fidelity = units or [], fidelity or {}
    out = []

    def add(hid, statement, keys, stat, thr, direction, note, finite_cols=None):
        groups = col.get(*keys) if keys else None
        if groups is None:
            out.append({"id": hid, "statement": statement, "verdict": "NOT RUN",
                        "evidence": "required runs unavailable (see skipped list)"})
            return
        n = col.n_seeds(*keys)
        if finite_cols is not None:  # runs whose statistic is undefined do not count as evidence
            n = min(n, _Collector.n_finite(groups[keys[0]], finite_cols))
        ci = hierarchical_bootstrap(groups, stat, n_boot=2000, return_boots=True)
        out.append({"id": hid, "statement": statement, "verdict": decide(ci, thr, direction, n),
                    "effect": ci["estimate"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                    "threshold": f"{direction} {thr}", "n_seeds": n, "bootstrap_unit": ci["unit"], "evidence": note,
                    "p_value": bootstrap_p(ci["boots"], thr, direction)})

    add("H1", "Text models have the highest evasion severity at equal visibility.",
        ["h1|text", "h1|image", "h1|tabular"], lambda m: m["h1|text"] - max(m["h1|image"], m["h1|tabular"]), 0.0, ">",
        "S_text - max(S_image, S_tabular), black-box evasion at standard budgets; text = "
        + _h1_text_source(units))
    add("H2", "Adversarial training costs more clean accuracy on images than on tabular MLPs.",
        ["h2|image", "h2|tabular"], lambda m: m["h2|image"] - m["h2|tabular"], 0.0, ">",
        "clean-accuracy drop (image) - drop (tabular MLP), paired per sample")

    def retained(m):
        ra_b, ra_o, ra_a = m["h3"]
        return (ra_a - ra_b) / (ra_o - ra_b) if (ra_o - ra_b) > 0.02 else np.nan

    add("H3", "Input preprocessing loses most of its benefit under adaptive attack.", ["h3"],
        retained, 0.5, "<", "fraction of oblivious-attack benefit retained under BPDA")
    h4_keys = sorted(k for k in col.g if k.startswith("h4|"))
    if h4_keys:
        col.g["h4"] = [a for k in h4_keys for a in col.g[k]]
        col.seeds["h4"] = set().union(*(col.seeds[k] for k in h4_keys))
    add("H4", "Evasion defences give little protection against poisoning and vice versa.",
        ["h4"] if h4_keys else [], lambda m: np.nanmax([m["h4"][0], m["h4"][1]]), 0.2, "<",
        "max(P(AT->backdoor), P(spectral->PGD)); valid only if diagonal controls pass", finite_cols=[0, 1])
    if h4_keys:
        pooled = {r["defence"]: r for r in sanity if r["scope"] == "pooled"}
        diag = [pooled[d] for d in ("adversarial_training", "spectral_signatures")]
        out[-1]["diagonal_controls"] = [r for r in sanity if r["scope"] == "pooled"]
        if any(r["status"] == "ineffective" for r in diag):
            out[-1]["verdict"] = "INVALID (diagonal control failed)"
            out[-1]["ineffective_defences"] = [r["defence"] for r in diag if r["status"] == "ineffective"]
        elif any(r["status"] == "insufficient data" for r in diag):
            out[-1]["verdict"] = "INSUFFICIENT DATA (diagonal control)"
    g5 = ["h5|mlp|small", "h5|xgboost|small", "h5|xgboost|large"]
    add("H5a", "GBDTs resist small-budget attacks better than an MLP.", g5,
        lambda m: m["h5|mlp|small"] - m["h5|xgboost|small"], 0.0, ">", "impact(MLP) - impact(XGB) at 0.05 sigma")
    add("H5b", "...but fall to constraint-aware attacks.", g5,
        lambda m: m["h5|xgboost|large"], 0.5, ">", "XGB impact, constraint-aware Square at 0.3 sigma")
    add("H6", "UCB reaches 95% of worst-case severity with >=40% fewer queries than the fixed suite.",
        ["h6"], lambda m: 1 - m["h6"][0] / m["h6"][1], 0.4, ">",
        "query reduction 1 - mean(q_UCB)/mean(q_RR) (ratio of means; censored runs charged the budget)")
    if "h6" in col.g:  # F1: secondary (post hoc) statistics next to the registered one
        h6 = np.concatenate([np.asarray(a, float) for a in col.g["h6"]])
        clusters = np.concatenate([np.full(len(a), i) for i, a in enumerate(col.g["h6"])])
        out[-1]["secondary"] = h6_secondary(h6[:, 0], h6[:, 1], clusters)
    out.append(_h7(units, holm, wilcoxon_less))
    out.append(_h8(fidelity))
    # F4: Holm-Bonferroni over every hypothesis with a p-value; raw and adjusted decisions side by side.
    adj = holm({h["id"]: h.get("p_value") for h in out})
    for h in out:
        a = adj.get(h["id"], {})
        h["p_holm"] = a.get("p_adj")
        h["verdict_holm"] = (h["verdict"] if h["verdict"] != "ACCEPT" else
                             "ACCEPT" if a.get("p_adj") is not None and a["p_adj"] < 0.05 else "INCONCLUSIVE (after Holm)")
    return out


def _h7(units: list[dict[str, Any]], holm: Any, wilcoxon_less: Any) -> dict[str, Any]:
    """Pre-registered H7 (PAPER.md): max-bandit vs ucb1_mean on the Phase D replay runs."""
    from arena.scoring.sensitivity import cluster_bootstrap
    from arena.search.bandit import MAX_STRATEGIES

    st = "A max-bandit strategy reaches 95% of worst-case severity with fewer queries than ucb1_mean."
    runs = maxbandit_runs(units)
    if runs.empty:
        return {"id": "H7", "statement": st, "verdict": "NOT RUN", "evidence": "no maxbandit units"}
    key = ["modality", "dataset", "model", "seed"]
    base = runs[runs.strategy == "ucb1_mean"].set_index(key).q_to_target
    per = {}
    for s in MAX_STRATEGIES:
        q = runs[runs.strategy == s].set_index(key).q_to_target.reindex(base.index)
        per[s] = {"pooled_reduction": float(1 - q.sum() / base.sum()), "p": wilcoxon_less(q.to_numpy(), base.to_numpy()),
                  "q": q.to_numpy()}
    adj = holm({s: v["p"] for s, v in per.items()})
    best = min(per, key=lambda s: adj[s]["p_adj"])
    clusters = np.asarray(["/".join(map(str, k[:3])) for k in base.index])
    ci = cluster_bootstrap({"u": base.to_numpy(), "m": per[best]["q"]}, clusters,
                           lambda d: 1 - d["m"].sum() / d["u"].sum())
    accept = any(v["pooled_reduction"] > 0 and adj[s]["p_adj"] < 0.05 for s, v in per.items())
    reject = all(v["pooled_reduction"] <= 0 for v in per.values())
    n_targets = len(set(clusters))
    verdict = "ACCEPT" if accept else "REJECT" if reject else "INCONCLUSIVE"
    if n_targets < 3:
        verdict = "INSUFFICIENT DATA"
    return {"id": "H7", "statement": st, "verdict": verdict, "effect": ci["estimate"], "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"], "threshold": "> 0 and Holm p < 0.05", "n_seeds": 5, "n_targets": n_targets,
            "bootstrap_unit": ci["unit"], "p_value": adj[best]["p_adj"], "best_strategy": best,
            "per_strategy": {s: {"pooled_reduction": round(v["pooled_reduction"], 4), "p_raw": v["p"],
                                 "p_holm": adj[s]["p_adj"]} for s, v in per.items()},
            "evidence": f"pooled reduction 1 - sum(q_S)/sum(q_ucb1_mean) of {best}; paired one-sided Wilcoxon, "
                        "Holm over 3 max strategies"}


def _h8(fid: dict[str, Any]) -> dict[str, Any]:
    """Pre-registered H8 (PAPER.md): scan at 10% budget vs reference, Kendall tau-b across all models."""
    st = "A scan at 10% of the reference budget ranks models with Kendall tau >= 0.7 against the reference."
    if not fid:
        return {"id": "H8", "statement": st, "verdict": "NOT RUN", "evidence": "no fidelity units"}
    summ = fid["summary"]
    row = summ[(summ.scope == "all") & (summ.budget_frac == 0.10) & (summ.strategy == fid["best_strategy"])]
    if row.empty:
        return {"id": "H8", "statement": st, "verdict": "NOT RUN", "evidence": "no 10% scan rows"}
    r = row.iloc[0]
    lo, hi = r.tau_ci_low, r.tau_ci_high
    verdict = ("INSUFFICIENT DATA" if r.n_models < 10 else "ACCEPT" if lo > 0.7 else "REJECT" if hi < 0.7
               else "INCONCLUSIVE")
    return {"id": "H8", "statement": st, "verdict": verdict, "effect": round(float(r.kendall_tau), 4),
            "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4), "threshold": "> 0.7 (CI lower bound)",
            "n_models": int(r.n_models), "bootstrap_unit": "models", "p_value": float(r["p_tau_le_0.7"]),
            "strategy": fid["best_strategy"], "strategy_chosen_from": fid["chosen_from"],
            "evidence": "Kendall tau-b, scan (10% budget, replay seeds 0-4) vs reference test-time severity"}


def export(out: Path, mode: str, seeds: list[int], units: list[dict[str, Any]],
           skipped: list[dict[str, str]], extensions: list[dict[str, Any]] | None = None,
           libs: dict[str, str] | None = None) -> dict[str, Any]:
    """Write every table from the unit files (deterministic tables carry no wall-clock times)."""
    libs = libs or collect_library_versions()
    _rebuild_store(out, units, libs)
    rows = [u["row"] for u in units if u["block"] == "train"]
    findings = [f for u in units for f in u.get("findings", [])]
    col = _Collector(units)
    sanity = defence_sanity(col)
    fid = _fidelity_outputs(out, units, mode)
    hyps = _hypotheses(col, sanity, units=units, fidelity=fid)
    timing_cols = ["train_seconds", "latency_ms"]
    runs = pd.DataFrame(rows)
    summary = pd.DataFrame()
    if len(runs):
        runs = runs.sort_values(["modality", "dataset", "model", "seed"]).reset_index(drop=True)
        summary = runs.groupby(["modality", "dataset", "model", "source", "primary_metric"]).agg(
            clean_mean=("clean_primary", "mean"), clean_std=("clean_primary", "std"),
            balanced_accuracy=("balanced_accuracy", "mean"), majority_baseline=("majority_primary", "mean"),
            n_seeds=("seed", "nunique")).reset_index()
        summary["published"] = [PUBLISHED.get((d, m)) for d, m in zip(summary.dataset, summary.model)]
        summary["published_source"] = [PUBLISHED_REF.get((d, m), (None, "none comparable"))[1]
                                       for d, m in zip(summary.dataset, summary.model)]
        summary["gap_to_published"] = summary["clean_mean"] - summary["published"]
        runs.drop(columns=timing_cols, errors="ignore").to_csv(out / "runs.csv", index=False)
    if findings:
        fdf = pd.DataFrame(findings).sort_values(["modality", "dataset", "model", "seed", "attack_name", "epsilon"],
                                                 na_position="last")
        ok = fdf[fdf.status == "ok"]
        if len(ok) and len(summary):
            worst = ok.groupby(["dataset", "model", "seed"]).severity_score.max().groupby(["dataset", "model"]).agg(["mean", "std"])
            summary = summary.merge(worst.rename(columns={"mean": "worst_sev_mean", "std": "worst_sev_std"}),
                                    left_on=["dataset", "model"], right_index=True, how="left")
        fdf.drop(columns=["details", "per_sample_success", "elapsed_seconds"], errors="ignore").to_csv(
            out / "findings.csv", index=False)
    if findings:
        _family_outputs(out, fdf, pd.DataFrame([u["trigger_control"] for u in units if u.get("trigger_control")]))
    _maxbandit_outputs(out, units)
    _constraint_outputs(out, units)
    summary.to_csv(out / "results_summary.csv", index=False)
    (out / "results_summary.tex").write_text(summary.to_latex(index=False, float_format="%.3f", na_rep="--", escape=True), encoding="utf-8")
    pd.DataFrame(sanity).to_csv(out / "defence_sanity.csv", index=False)
    pd.DataFrame([{"dataset": u["spec"]["dataset"], "model": u["spec"]["model"], "seed": u["seed"], "block": u["block"],
                   "seconds": u.get("seconds")} for u in units]).to_csv(out / "unit_timings.csv", index=False)
    bandit = [{"dataset": u["spec"]["dataset"], "model": u["spec"]["model"], **b} for u in units
              if u["block"] == "bandit" for b in u["extra"]["bandit"]["runs"]]
    pd.DataFrame(bandit).to_csv(out / "bandit_benchmark.csv", index=False)
    payload = {"mode": mode, "seeds": seeds, "bootstrap_unit": "runs (outer) > samples (inner)",
               "decision_rule": "ACCEPT/REJECT only if the 95% CI excludes the threshold; "
                                "INSUFFICIENT DATA with < 3 seeds",
               "hypotheses": hyps, "defence_sanity": sanity, "skipped": skipped, "library_versions": libs,
               "seed_extensions": extensions or [], "multiplicity": "Holm-Bonferroni over H1-H8 (p_holm, verdict_holm)",
               "n_units": len(units),
               "limitations": [x.strip() for x in __doc__.split("KNOWN LIMITATIONS")[1].split(";")]}
    (out / "hypotheses.json").write_text(json.dumps(_jsonable(payload), indent=2, default=str), encoding="utf-8")
    _notebook(out)
    _results_md(out, payload, summary)
    for h in hyps:
        ci = f"[{h.get('ci_low')}, {h.get('ci_high')}]" if "ci_low" in h else ""
        print(f"  [{h['verdict']:>12}] {h['id']}: effect={h.get('effect')} {ci} ({h['evidence']})")
    return payload


def write_table(df: pd.DataFrame, stem: Path, float_format: str = "%.3f") -> None:
    """CSV + LaTeX pair; the LaTeX is \\input by paper/main.tex, so numbers are never typed by hand."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".tex").write_text(df.to_latex(index=False, float_format=float_format, na_rep="--", escape=True),
                                        encoding="utf-8")


def _family_outputs(out: Path, fdf: pd.DataFrame, controls: pd.DataFrame | None = None) -> None:
    """Phase C tables/figure: per-family severity, rankings, poisoning resistance, weight sensitivity."""
    from arena.report.plots import plot_family_heatmap
    from arena.scoring.sensitivity import gate_sensitivity, weight_sensitivity
    from arena.scoring.tables import (
        family_matrix,
        family_severity,
        model_rankings,
        poisoning_resistance,
    )

    tdir, fig = out / "tables", out / "figures"
    write_table(family_severity(fdf), tdir / "family_severity")
    wide = family_matrix(fdf)
    write_table(wide, tdir / "family_matrix", "%.2f")
    write_table(model_rankings(fdf), tdir / "model_rankings")
    write_table(poisoning_resistance(fdf, controls=controls), tdir / "poisoning_resistance", "%.4f")
    write_table(gate_sensitivity(fdf), tdir / "gate_sensitivity", "%.3f")
    sens = weight_sensitivity(fdf)
    write_table(sens, tdir / "sensitivity_weights", "%.3f")
    if len(sens):
        summ = sens.groupby(["scope", "weight"]).agg(min_tau=("kendall_tau", "min"),
                                                    min_top3=("top3_overlap", "min")).reset_index()
        write_table(summ, tdir / "sensitivity_summary", "%.3f")
    if len(wide):
        plot_family_heatmap(wide, fig / "severity_heatmap")


def maxbandit_runs(units: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per (target, strategy, replay seed) from the maxbandit units."""
    rows = []
    for u in units:
        if u["block"] != "maxbandit":
            continue
        bm = u["extra"]["maxbandit"]
        for r in bm["runs"]:
            rows.append({"modality": u["spec"]["modality"], "dataset": u["spec"]["dataset"], "model": u["spec"]["model"],
                         "strategy": r["strategy"], "seed": r["seed"], "q_to_target": r["q_to_target"],
                         "q_frac": r["q_to_target"] / bm["query_budget"], "censored": r["censored"], "auc": r["auc"],
                         "recommended": r["recommended"], "worst_arm": bm["worst_arm"], "n_arms": bm["n_arms"],
                         "budget": bm["query_budget"]})
    return pd.DataFrame(rows)


def strategy_summary(runs: pd.DataFrame) -> pd.DataFrame:
    """Per modality x strategy: median queries-to-95%, pooled reduction and win rate vs baselines, AUC."""
    if runs.empty:
        return runs
    key = ["modality", "dataset", "model", "seed"]
    out = []
    for (mod, strat), g in runs.groupby(["modality", "strategy"]):
        row = {"modality": mod, "strategy": strat, "n_runs": len(g), "median_q_frac": g.q_frac.median(),
               "censored_frac": g.censored.mean(), "mean_auc": g.auc.mean()}
        for base in ("round_robin_max", "ucb1_mean"):
            b = runs[(runs.modality == mod) & (runs.strategy == base)].set_index(key).q_to_target
            m = g.set_index(key).q_to_target.reindex(b.index)
            row[f"pooled_reduction_vs_{base}"] = 1 - m.sum() / b.sum() if b.sum() else np.nan
            row[f"win_rate_vs_{base}"] = float(((m < b) + 0.5 * (m == b)).mean())
        out.append(row)
    return pd.DataFrame(out)


def best_strategy_for(out: Path, units: list[dict[str, Any]], mode: str) -> tuple[str | None, str]:
    """Pre-registered H8 rule: the strategy with the highest mean anytime AUC in the FAST-mode run."""
    from arena.ablations import best_strategy

    src, chosen_from = units, "this run"
    if mode != "fast":
        import os

        cands = [Path(os.environ["ARENA_FAST_DIR"])] if os.environ.get("ARENA_FAST_DIR") else [out / "fast", out.parent / "fast"]
        fast = next((c for c in cands if any((c / "units").glob("*__maxbandit__*.json"))), None)
        if fast is not None:
            src = load_units(fast, "maxbandit")
            chosen_from = f"fast-mode run {fast}"
        else:
            chosen_from = "this run (DEVIATION: fast-mode maxbandit units not found)"
    src = [u for u in src if u["block"] == "maxbandit"]
    return (best_strategy(src) if src else None), chosen_from


def _fidelity_outputs(out: Path, units: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    """Phase E tables (fidelity rows + summary) and the tau-vs-budget figure; returns the H8 inputs."""
    from arena.fidelity import fidelity_rows, fidelity_summary, gate_breakdown, gate_rows

    fu = [u for u in units if u["block"].startswith("fidelity")]
    if not fu:
        return {}
    best, chosen_from = best_strategy_for(out, units, mode)
    strategies = [x for x in dict.fromkeys([best, "round_robin"]) if x]
    rows = fidelity_rows(fu, strategies)
    summ = fidelity_summary(rows)
    write_table(rows.drop(columns=["reference_seconds", "scan_seconds_est"]), out / "tables" / "fidelity_rows", "%.4f")
    write_table(summ.drop(columns=["mean_scan_seconds_est", "mean_reference_seconds"]), out / "tables" / "fidelity", "%.3f")
    write_table(summ[["scope", "budget_frac", "strategy", "false_pass_rate", "false_fail_rate", "n_ref_high", "n_models"]],
                out / "tables" / "gate_errors", "%.3f")
    summ[["scope", "budget_frac", "strategy", "mean_scan_seconds_est", "mean_reference_seconds"]].to_csv(
        out / "fidelity_timings.csv", index=False)
    scans = gate_rows(fu, strategies)
    write_table(scans, out / "tables" / "gate_scans", "%.4f")
    write_table(gate_breakdown(scans), out / "tables" / "gate_breakdown", "%.3f")
    from arena.report.plots import plot_fidelity

    plot_fidelity(summ, out / "figures" / "fidelity_tau")
    return {"summary": summ, "best_strategy": best, "chosen_from": chosen_from, "n_models": int(rows.model_id.nunique())}


def _constraint_outputs(out: Path, units: list[dict[str, Any]]) -> None:
    """Row-level valid success of ART, ARENA and CAA, with paired differences on identical rows."""
    from arena.constraint_study import paired_differences, study_rows, study_summary

    rows = study_rows([u for u in units if u["block"] in ("constraints", "caa")])
    if rows.empty:
        return
    write_table(rows.drop(columns="_vs"), out / "tables" / "constraint_rows", "%.4f")
    write_table(study_summary(rows), out / "tables" / "constraint_study", "%.3f")
    write_table(paired_differences(rows), out / "tables" / "constraint_differences", "%.3f")


def _maxbandit_outputs(out: Path, units: list[dict[str, Any]]) -> None:
    """Phase D tables and anytime-curve figures (fraction of worst case found vs normalised queries)."""
    runs = maxbandit_runs(units)
    if runs.empty:
        return
    write_table(runs, out / "tables" / "bandit_runs", "%.4f")
    write_table(strategy_summary(runs), out / "tables" / "bandit_strategies", "%.3f")
    from arena.report.plots import plot_anytime_curves

    curves = []
    grid = np.linspace(0, 1, 101)
    for u in units:
        if u["block"] != "maxbandit":
            continue
        bm = u["extra"]["maxbandit"]
        for r in bm["runs"]:
            q = np.asarray(r["queries"], float) / bm["query_budget"]
            f = np.asarray(r["fraction_found"], float)
            idx = np.searchsorted(q, grid, side="right") - 1
            curves.append({"modality": u["spec"]["modality"], "strategy": r["strategy"],
                           "curve": np.where(idx >= 0, f[np.clip(idx, 0, None)] if len(f) else 0.0, 0.0)})
    plot_anytime_curves(curves, grid, out / "figures" / "anytime")


def _results_md(out: Path, payload: dict[str, Any], summary: pd.DataFrame) -> None:
    """Write RESULTS.md: generated from this run's data only, so it never drifts from the CSVs."""
    lines = [f"# ARENA results ({payload['mode']} mode, seeds {payload['seeds']})", "",
             "Generated by `arena reproduce --paper`; do not edit by hand.", "",
             f"Decision rule: {payload['decision_rule']}. Bootstrap: {payload['bootstrap_unit']}.", "",
             "## Hypotheses", "", "| H | Verdict | Holm-adjusted | Effect | 95% CI | Threshold | p | p (Holm) | Seeds | Statistic |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda v: "--" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.4g}"  # noqa: E731
    for h in payload["hypotheses"]:
        ci = f"[{h['ci_low']}, {h['ci_high']}]" if "ci_low" in h else "--"
        lines.append(f"| {h['id']} | **{h['verdict']}** | {h.get('verdict_holm', '--')} | {h.get('effect', '--')} | {ci} | "
                     f"{h.get('threshold', '--')} | {fmt(h.get('p_value'))} | {fmt(h.get('p_holm'))} | "
                     f"{h.get('n_seeds', h.get('n_models', '--'))} | {h['evidence']} |")
    for h in payload["hypotheses"]:
        if h.get("secondary"):
            sec = h["secondary"]
            lines += ["", f"{h['id']} secondary statistics ({sec['label']}): pooled reduction "
                      f"{sec['pooled_reduction']['estimate']} [{sec['pooled_reduction']['ci_low']}, {sec['pooled_reduction']['ci_high']}], "
                      f"median log-ratio {sec['median_log_ratio']['estimate']}, win rate {sec['win_rate']}, "
                      f"Wilcoxon p {sec['wilcoxon_p_less']}, pilot mean-of-ratios {sec['mean_per_run_ratio_pilot_statistic']}."]
    if payload.get("seed_extensions"):
        lines += ["", "Seed extensions (F2): " + "; ".join(f"{e['hypotheses']} -> seeds {e['seeds']} {e.get('note', '')}"
                                                            for e in payload["seed_extensions"])]
    lines += ["", "## Defence sanity (own-threat protection, pooled)", "",
              "| Defence | Own threat | Protection | 95% CI | Status |", "|---|---|---|---|---|"]
    lines += [f"| {r['defence']} | {r['own_threat']} | {r['protection']} | [{r['ci_low']}, {r['ci_high']}] | {r['status']} |"
              for r in payload["defence_sanity"] if r["scope"] == "pooled"]
    lines += ["", "## Clean baselines and worst-case severity", ""]
    if len(summary):
        cols = ["modality", "dataset", "model", "primary_metric", "clean_mean", "clean_std", "balanced_accuracy",
                "majority_baseline", "published", "gap_to_published", "worst_sev_mean", "n_seeds"]
        t = summary[[c for c in cols if c in summary]].round(3).astype(str)
        lines += ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
        lines += ["| " + " | ".join(r) + " |" for r in t.values.tolist()]
    if payload["skipped"]:
        lines += ["", "## Skipped (real data unavailable; never substituted)", ""]
        lines += [f"- `{s['run']}`: {s['reason']}" for s in payload["skipped"]]
    lines += ["", "## Known limitations", ""] + [f"- {x}" for x in payload["limitations"] if x]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _notebook(out: Path) -> None:
    try:
        import nbformat as nbf
    except ImportError:  # optional extra: every table and verdict is already written
        print("[export] arena_analysis.ipynb not written: nbformat is not installed (pip install -e .[notebook])", flush=True)
        return

    nb = nbf.v4.new_notebook()
    code = [
        "import json, pandas as pd\nimport plotly.express as px\n"
        "summary = pd.read_csv('results_summary.csv'); findings = pd.read_csv('findings.csv')\n"
        "hyp = json.load(open('hypotheses.json'))\nsummary",
        "pd.DataFrame(hyp['hypotheses'])[['id','verdict','effect','ci_low','ci_high','threshold','evidence']]",
        "pd.DataFrame(hyp['defence_sanity'])",
        "pd.DataFrame(hyp['skipped'])",
        "ok = findings[findings.status == 'ok']\n"
        "px.box(ok, x='family', y='severity_score', color='modality', points='all',\n"
        "       title='ML-Severity by threat family and modality (all seeds)')",
        "heat = ok.groupby(['family','model']).severity_score.max().unstack()\n"
        "px.imshow(heat, text_auto='.1f', title='Worst-case severity: threat family x model')",
        "bandit = pd.read_csv('bandit_benchmark.csv')\n"
        "bandit.assign(reduction=1 - bandit.ucb_queries / bandit.rr_queries).groupby(['dataset','model']).reduction.describe()",
    ]
    nb["cells"] = [nbf.v4.new_markdown_cell(
        "# ARENA paper analysis\nGenerated by `arena reproduce --paper`. Verdicts use pre-registered "
        "decision rules with hierarchical-bootstrap 95% CIs (runs > samples).")] + [nbf.v4.new_code_cell(c) for c in code]
    nbf.write(nb, out / "arena_analysis.ipynb")

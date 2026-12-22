"""Published pretrained checkpoints (Phase B): RobustBench CIFAR-10 and TextAttack/HF text models.

A zoo model is requested with `ModelConfig(name="zoo:<key>")`. Zoo models are frozen: ARENA never
retrains them, so poisoning is "not applicable" for them (measured on trainable models instead).

DECISIONS
* Image (optional extra `arena[robustbench]`): three CIFAR-10 L-inf 8/255 entries, chosen small
  enough to attack on a CPU: the undefended "Standard" WRN-28-10 and two adversarially trained
  ResNet-18-class models. Published clean accuracies are copied from the RobustBench leaderboard
  files model_info/cifar10/Linf/<name>.json (github.com/RobustBench/robustbench, read 2026-12-20).
  RobustBench models take [0, 1] NCHW input and normalise internally, matching our loader.
* Text: TextAttack model-zoo checkpoints (Morris et al., 2020). Published accuracies are the
  "eval set accuracy" in each model card (README.md), or eval_results_sst-2.txt for the SST-2
  model, which has no card. All were fine-tuned with max_length 128, which we keep.
  No substitution was needed: every planned checkpoint exists and loads.
* Clean accuracy is checked on the fixed test subset of the dataset loader (`split_seed=0`); on a
  CPU that is 1,000 images for CIFAR-10 (sampling s.e. about 1 point), reported with the subset size.
"""

from __future__ import annotations

from typing import Any

ZOO: dict[str, dict[str, Any]] = {
    "rb_standard": {"modality": "image", "dataset": "cifar10", "kind": "robustbench", "id": "Standard",
                    "arch": "WideResNet-28-10", "defence": "none", "published_clean": 0.9478,
                    "published_robust": 0.0, "source": "RobustBench model_info/cifar10/Linf/Standard.json"},
    "rb_wong2020fast": {"modality": "image", "dataset": "cifar10", "kind": "robustbench", "id": "Wong2020Fast",
                        "arch": "PreActResNet-18", "defence": "FGSM-RS adversarial training",
                        "published_clean": 0.8334, "published_robust": 0.4321,
                        "source": "RobustBench model_info/cifar10/Linf/Wong2020Fast.json"},
    "rb_sehwag2021_r18": {"modality": "image", "dataset": "cifar10", "kind": "robustbench", "id": "Sehwag2021Proxy_R18",
                          "arch": "ResNet-18", "defence": "PGD adversarial training + proxy data",
                          "published_clean": 0.8459, "published_robust": 0.5554,
                          "source": "RobustBench model_info/cifar10/Linf/Sehwag2021Proxy_R18.json"},
    "ta_bert_imdb": {"modality": "text", "dataset": "imdb", "kind": "hf", "id": "textattack/bert-base-uncased-imdb",
                     "arch": "BERT-base", "published_clean": 0.89088, "source": "model card README.md"},
    "ta_distilbert_imdb": {"modality": "text", "dataset": "imdb", "kind": "hf",
                           "id": "textattack/distilbert-base-uncased-imdb", "arch": "DistilBERT",
                           "published_clean": 0.88, "source": "model card README.md"},
    "ta_bert_sst2": {"modality": "text", "dataset": "sst2", "kind": "hf", "id": "textattack/bert-base-uncased-SST-2",
                     "arch": "BERT-base", "published_clean": 0.92431, "source": "eval_results_sst-2.txt"},
    "ta_bert_ag_news": {"modality": "text", "dataset": "ag_news", "kind": "hf", "id": "textattack/bert-base-uncased-ag-news",
                        "arch": "BERT-base", "published_clean": 0.95145, "source": "model card README.md"},
    "ta_distilbert_ag_news": {"modality": "text", "dataset": "ag_news", "kind": "hf",
                              "id": "textattack/distilbert-base-uncased-ag-news", "arch": "DistilBERT",
                              "published_clean": 0.94789, "source": "model card README.md"},
}


def zoo_available(key: str) -> tuple[bool, str]:
    """Whether the optional library behind a zoo entry imports; otherwise the reason."""
    kind = ZOO[key]["kind"]
    try:
        __import__("robustbench" if kind == "robustbench" else "transformers")
        return True, ""
    except Exception as exc:  # noqa: BLE001 - any import failure means "not run"
        extra = "arena[robustbench]" if kind == "robustbench" else "arena[text]"
        return False, f"not run: {type(exc).__name__}: {exc} (install {extra})"


def load_zoo_target(key: str, dataset: Any, device: str = "cpu", cache_dir: str = "data_cache") -> Any:
    """Load a frozen zoo checkpoint as a Target. Raises RuntimeError if its library is missing."""
    from arena.core.target import HuggingFaceTextTarget, PyTorchTarget

    if key not in ZOO:
        raise ValueError(f"Unknown zoo model '{key}'. Available: {sorted(ZOO)}")
    z = ZOO[key]
    ok, reason = zoo_available(key)
    if not ok:
        raise RuntimeError(reason)
    meta = {"family": z["kind"], "model_name": f"zoo:{key}", "zoo_id": z["id"], "frozen": True,
            "published_clean": z["published_clean"], "published_source": z["source"]}
    if z["kind"] == "robustbench":
        from robustbench.utils import load_model

        model = load_model(model_name=z["id"], dataset=z["dataset"], threat_model="Linf",
                           model_dir=f"{cache_dir}/robustbench_models")
        return PyTorchTarget(model, modality="image", num_classes=10, constraints=dataset.constraints, device=device,
                             batch_size=128, name=f"{dataset.name}_{key}", metadata=meta)
    return HuggingFaceTextTarget(z["id"], num_classes=dataset.num_classes, max_length=128, device=device,
                                 constraints=dataset.constraints, name=f"{dataset.name}_{key}", metadata=meta)


def check_zoo(keys: list[str] | None = None, n_test: "int | None | dict[str, int | None]" = None, device: str = "cpu",
              out_dir: str = "outputs/paper_v2/tables") -> "Any":
    """Clean accuracy of each zoo model on the loader's fixed test subset vs its published figure.

    Writes clean_vs_published.csv/.tex. A model whose library is missing gets a "not run: ..." row.
    `n_test` is a test-subset size, None for the full test set, or a {modality: size} dict. Default:
    full CIFAR-10 test set (10k images; ~5 min on a CPU) and fixed 1,000-text subsets.
    """
    if n_test is None:
        n_test = {"image": None, "text": 1000}
    import time
    from pathlib import Path

    import pandas as pd

    from arena.core.config import DataConfig
    from arena.core.runner import evaluate_target
    from arena.data import load_dataset

    rows = []
    for key in keys or list(ZOO):
        z = ZOO[key]
        row = {"model": key, "checkpoint": z["id"], "modality": z["modality"], "dataset": z["dataset"],
               "arch": z["arch"], "published_clean": z["published_clean"], "published_source": z["source"]}
        ok, reason = zoo_available(key)
        if not ok:
            rows.append({**row, "status": reason})
            continue
        ds = load_dataset(DataConfig(name=z["dataset"], modality=z["modality"], source="real",
                                     max_train_samples=10,
                                     max_test_samples=n_test.get(z["modality"]) if isinstance(n_test, dict) else n_test), seed=0)
        t0 = time.perf_counter()
        t = load_zoo_target(key, ds, device=device)
        m = evaluate_target(t, ds.X_test, ds.y_test, ds.primary_metric)
        n = len(ds.y_test)
        rows.append({**row, "status": "ok", "n_test": n, "clean_accuracy": round(m["accuracy"], 4),
                     "gap": round(m["accuracy"] - z["published_clean"], 4),
                     "sampling_se": round(float((m["accuracy"] * (1 - m["accuracy"]) / n) ** 0.5), 4),
                     "seconds": round(time.perf_counter() - t0, 1)})
        print(f"[zoo] {key}: {m['accuracy']:.4f} vs published {z['published_clean']} (n={n})", flush=True)
    df = pd.DataFrame(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "clean_vs_published.csv", index=False)
    cols = [c for c in ("model", "arch", "dataset", "n_test", "clean_accuracy", "published_clean", "gap", "status") if c in df]
    (out / "clean_vs_published.tex").write_text(df[cols].to_latex(index=False, float_format="%.4f", na_rep="--", escape=True),
                                               encoding="utf-8")
    return df

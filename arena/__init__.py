"""ARENA - Automated Red/Blue Evaluation Arena for ML Models.

One-line pitch: "pytest for ML security."

Responsible-use notice:
    ARENA implements only published adversarial ML attacks and defences from
    peer-reviewed literature for defensive evaluation, benchmarking, and
    regression testing of classifiers on authorized/public datasets offline.
    Do not use this toolkit against systems you do not own or have explicit
    written permission to assess.
"""

from __future__ import annotations

__version__ = "0.1.0"

BANNER = (
    "ARENA v{version} | Automated Red/Blue Evaluation Arena for ML Models\n"
    "RESPONSIBLE USE: Defensive evaluation only using published methods on "
    "public or authorized models offline."
).format(version=__version__)

DECISIONS = """
DECISIONS (Engineering & Design Choices)
--------------------------------------
1. Python & Pinning: Python 3.11 with numpy pinned to 1.26.4 for maximum
   compatibility across scikit-learn, XGBoost, PyTorch, ART, Foolbox, and
   TextAttack without numpy 2.x ABI breakage.
2. Offline-First & CPU-First: Every dataset loader attempts to load cached/public
   data (OpenML, torchvision, HuggingFace) and falls back cleanly to a
   deterministic, realistic synthetic generator matching the dataset schema,
   class balance, and feature constraints when offline or under --fast.
   PyTorch auto-detects CUDA -> MPS -> CPU.
3. Optional Third-Party Adapters: ART, Foolbox, TextAttack, ONNX, Transformers,
   WeasyPrint, and MLflow are wrapped behind thin lazy adapters so dependency
   conflicts never break the core `arena` package. Native implementations of
   published attacks (FGSM, PGD, Square, HopSkipJump-lite, DeepWordBug,
   TextFooler-lite, transfer, corruptions, label-flip, backdoor) provide fast,
   reproducible, constraint-aware CPU execution out of the box.
4. Imbalanced Data & Zero-Guard: Primary metric switches automatically to
   macro-F1 when minority class share < 10% (e.g., Credit Card Fraud).
   ML-Severity guards against clean metric <= 1e-12 to avoid division by zero.
5. Storage Keying: Results are persisted in both SQLite (metadata/queryable
   tables) and Parquet (analytics/notebooks), keyed by canonical SHA-256
   `config_hash` + `run_id`, with full installed `library_versions` JSON.
6. PDF Generation: Uses WeasyPrint when system GTK/Pango libraries are present
   and falls back automatically to ReportLab pure-Python PDF rendering so PDF
   export works reliably on Windows PowerShell and WSL2.
7. Trade-Off Index: T = (RA_def - RA_base) / max(CA_base - CA_def, 0.005),
   always paired with raw CA_base, CA_def, RA_base, RA_def values.
8. Bootstrap CIs: 95% percentile bootstrap CIs explicitly record the bootstrap
   unit ("samples" or "seeds") alongside every interval.
9. Text Embedding Similarity: Uses TF-IDF/character-ngram cosine similarity
   fallback when pretrained sentence/word embeddings are unavailable offline,
   enforcing both similarity threshold and max word-edit fraction.
10. Tabular Constraints: Preprocessing (scaling/one-hot) is strictly fit on
    train only. Constraint projection enforces valid categorical domains,
    integer rounding, range clipping, and exact preservation of immutable
    features after every perturbation step.
""".strip()

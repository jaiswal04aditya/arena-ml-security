# ARENA — Automated Red/Blue Evaluation Arena for ML Models

*"pytest for ML security."* Point ARENA at a classifier. It attacks the model with a
budget-limited, self-selecting set of published attacks and searches for the best combination
of defences. Every finding gets a 0–10 ML-Severity score and an OWASP ML Top 10 tag, and the
results come out as a CI gate, a report (JSON, SARIF, HTML, PDF) and a live dashboard.

**Research question.** Which common attacks hurt image, tabular and text classifiers most?
Which defences actually help? Can a budget-aware search find the worst case faster than a
fixed attack suite?

> **Responsible use.** ARENA implements only attacks already published in the literature. It is
> meant for offline, defensive evaluation of models you own or are authorised to test, on public
> data.

---

## Contents
- [Install](#install)
- [Quickstart](#quickstart)
- [Reproduce the paper](#reproduce-the-paper)
- [CI scanning](#ci-scanning)
- [How it works](#how-it-works)
- [Datasets, models and threats](#datasets-models-and-threats)
- [Repository layout](#repository-layout)
- [Known limitations](#known-limitations)
- [Testing](#testing)
- [Citation](#citation)

## Scope: what can it evaluate?

| | Supported | Not supported |
|---|---|---|
| Task | **Classification** (binary and multi-class) | regression, detection, segmentation, ranking, LLM/generative models |
| Modality | images (NCHW in [0,1]), tabular (numeric + one-hot), text (strings) | audio, video, graphs, time series (unless flattened to tabular) |
| Frameworks | scikit-learn, XGBoost, PyTorch, ONNX, Hugging Face sequence classifiers, any `predict_proba` callable (`CallableTarget`) | — |
| `arena scan` CLI | tabular models pickled with joblib + a CSV | image/text models: use the Python API or the dashboard |

What runs depends on what the model exposes. Gradients (PyTorch) enable white-box attacks;
otherwise ARENA uses black-box attacks and logs the white-box ones as "not applicable".
Poisoning needs a model ARENA can retrain, so it is "not applicable" for frozen checkpoints and
for uploaded pickles. New users: start with [USER_GUIDE.md](USER_GUIDE.md) (how it works, how to use
it, how to read the results). For a panel walkthrough see [DEMO.md](DEMO.md).

## Install

Requires Python 3.11. Runs on Windows (PowerShell), WSL2, Linux and macOS. ARENA is CPU-first;
CUDA or MPS is detected and used automatically if present.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e ".[text,dev,notebook,dashboard]"
```

On Linux, macOS or WSL2, use `.venv/bin/python` instead. Optional extras: `onnx`, `tracking`
(MLflow), `weasyprint` (HTML-to-PDF via GTK; ReportLab is the default PDF backend) and
`attacks` (Foolbox).

Or use Docker:

```powershell
docker compose -f docker/docker-compose.yml up --build   # dashboard on http://localhost:8501
```

## Quickstart

```powershell
arena --help                                              # commands + design DECISIONS
arena train  --config configs/tabular_adult.yaml --fast   # baseline, stored by config hash
arena attack --config configs/tabular_adult.yaml --fast   # threat portfolio + severity
arena arena  --config configs/tabular_adult.yaml --fast   # defence search + 3 self-play rounds
arena report --help                                       # JSON / SARIF / HTML / PDF report
arena dashboard                                           # Streamlit live demo
```

The first run downloads the dataset into `data_cache/`. Real data is the default. A dataset that
can't be downloaded raises an error: ARENA never silently substitutes synthetic data. Set
`data.source: synthetic` in a config only for offline smoke tests.

## Reproduce the paper

```powershell
arena reproduce --paper --fast          # CPU-hours scale, 3 seeds, 100 attacked samples
arena reproduce --paper --full          # paper protocol, up to 1000 attacked samples
arena reproduce --paper --only adult --seed 0   # one dataset, one seed (smoke run)
```

Outputs go to `outputs/paper/`:

| File | Contents |
|---|---|
| `RESULTS.md` | Human-readable summary: baselines, H1–H6 verdicts with CIs, skipped runs |
| `results_summary.csv` / `.tex` | Clean metric ± std, gap to published accuracy, worst-case severity |
| `findings.csv` | Every (model, threat, ε, seed) finding with severity components |
| `runs.csv` | One row per trained model (data source, sizes, timings, H4 impacts) |
| `bandit_benchmark.csv` | UCB vs round-robin queries-to-95% per target and seed |
| `hypotheses.json` | Verdicts, effects, CIs, decision rule, limitations, library versions |
| `arena_analysis.ipynb` | Analysis notebook (heatmap, severity by family, bandit table) |
| `paper_results.db`, `parquet/` | SQLite + Parquet store, every row keyed by config hash |

**Protocol.** Train/test splits are fixed (`split_seed=0`). The run seeds (0, 1, 2) vary model
initialisation, data order and attack randomness. Preprocessing is fit on the training split
only. Attacks target initially-correct test samples. For the hypotheses, a pre-registered
decision rule is applied to 95% confidence intervals from a hierarchical bootstrap (resample
runs, then the attacked samples within each run): ACCEPT or REJECT only when the CI clears the
threshold, otherwise INCONCLUSIVE. See [PAPER.md](PAPER.md) for how each hypothesis is turned into
a measurable effect.

## CI scanning

```powershell
arena demo-ci                                  # builds a weak and a hardened demo model
arena scan --model outputs/ci_demo/weak_model.pkl --data outputs/ci_demo/demo_data.csv --fail-on high
```

`arena scan` exits non-zero if any finding is in the `--fail-on` band or above
(`none|low|medium|high|critical`). It writes JSON, SARIF (for GitHub code scanning), HTML and
PDF. `.github/workflows/arena-ci.yml` runs lint, the tests and a fast scan on every push.

## How it works

```
Target adapter ──► Red team (UCB bandit over attack × ε arms) ──► findings ──► ML-Severity + OWASP
      ▲                                                                              │
      └──── Blue team (evolutionary defence-stack search, Pareto front) ◄── self-play ┘
                      3 rounds: defend → adaptive re-attack (BPDA + EOT)
```

- **Target interface.** Any model is wrapped as a `Target` with `predict_proba`, optional
  gradients, a modality tag, input constraints and a query counter. Adapters exist for sklearn,
  XGBoost, PyTorch, ONNX and Hugging Face.
- **Red team.** Each (attack, ε) pair is an arm. UCB1 spends a query budget on small-batch pulls.
  The benchmark measures the queries needed before the recommended arm's true severity reaches,
  and stays at, ≥95% of the worst case found by exhaustive search.
- **Blue team.** Defences are composable: adversarial training (FGSM-RS inside the training loop
  for PyTorch models), augmentation, randomized smoothing, input preprocessing (a deliberately
  weak control), robust trees, loss-based poison filtering and spectral signatures. An
  evolutionary search finds the Pareto front of robust accuracy, clean accuracy and latency.
- **ML-Severity (0–10).** `S = 10·(0.7·I + 0.3·E)`, where `E = mean(K, C, V)` (attacker
  knowledge, cost, visibility). `I` is the clipped relative drop in the task metric (macro-F1 on
  imbalanced data); for backdoors it is the attack success rate. `S = 0` when `I = 0`. Bands:
  low < 4, medium < 7, high < 9, critical ≥ 9. The component values are always shown next to
  the score, and a sensitivity analysis varies the weights by ±0.1 and reports Kendall τ.
- **OWASP mapping.** Evasion → ML01, poisoning → ML02. Corruption and shift are tagged
  *non-adversarial robustness*.
- **Trade-Off Index.** `T = (RA_def − RA_base) / max(CA_base − CA_def, 0.5 pp)`, always reported
  with the raw values.

## Datasets, models and threats

| Modality | Datasets (real shift set) | Models |
|---|---|---|
| Tabular | Adult · Credit-Card Fraud (2nd half, chronological) · Bank Marketing (last 20%, chronological) | LogReg, XGBoost, Random Forest, MLP |
| Image | Fashion-MNIST · CIFAR-10 (CIFAR-10.1 v6) · GTSRB | compact ResNet-18, small ViT, CNN |
| Text | IMDb (→SST-2) · SST-2 (→IMDb) · AG News | TF-IDF+LR, DistilBERT, BERT (published fine-tuned checkpoints) |

| Family | Attacks |
|---|---|
| Evasion, white-box | FGSM, PGD, BPDA+EOT (adaptive) |
| Evasion, black-box | Square, HopSkipJump (ART), transfer, TextFooler-style, DeepWordBug-style |
| Corruption | images: Gaussian noise, brightness, contrast, cutout · tabular: sensor noise, median replacement · text: typos, word drops |
| Shift | the real shift sets above ("not applicable" where none exists) |
| Poisoning | label flip and backdoor at 1/5/10%, run through the victim's own defence pipeline |

Tabular attacks keep categoricals one-hot, integers integral and immutable features (e.g. age,
race, sex) unchanged. Text attacks cap the share of changed words and require a minimum
similarity. An attack that can't apply is logged "not applicable" with the reason.

## Repository layout

```
arena/
  core/        target.py, config.py, runner.py, results_store.py
  data/        real loaders + constraint definitions (synthetic generators for tests only)
  models/      baseline trainers per modality
  attacks/     evasion/, corruption/, shift/, poisoning/, adapters.py (ART, Foolbox, TextAttack)
  defences/    composable Defence implementations
  search/      bandit.py, evolution.py, selfplay.py
  scoring/     severity.py, tradeoff.py, sensitivity.py (hierarchical bootstrap, verdicts)
  report/      templates, plots, sarif.py, pdf.py
  experiments.py  paper matrix + H1–H6 tests
  cli.py       train, attack, defend, arena, scan, report, dashboard, reproduce, ...
  dashboard/   Streamlit app
configs/  tests/  scripts/  docker/  .github/workflows/
```

## Known limitations

- The text attacks use a fixed synonym list and TF-IDF similarity, not counter-fitted embeddings
  and USE as in the original papers. Reported text severities are therefore **lower bounds**.
- The CPU training schedules under-train the image models compared with published results. The
  gap is reported per row in `results_summary.csv`.
- Transformer checkpoints are frozen, so poisoning them is reported as "not applicable".
  Poisoning on text is measured on TF-IDF+LR.
- Query counting for BPDA charges gradient calls to the undefended base model.

## Testing

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ruff check arena tests scripts
```

Unit tests use explicit synthetic data so they run offline. The paper runner uses real data only.

## Citation

```bibtex
@misc{arena2026,
  title  = {ARENA: Budget-Aware Red/Blue Evaluation of Image, Tabular and Text Classifiers},
  author = {TODO},
  year   = {2026},
  note   = {Software and experiments: https://github.com/TODO/arena}
}
```

License: MIT (see `pyproject.toml`).

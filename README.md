# ARENA — Automated Red/Blue Evaluation Arena for ML Models

[![ARENA ML Security CI](https://github.com/jaiswal04aditya/arena-ml-security/actions/workflows/arena-ci.yml/badge.svg)](https://github.com/jaiswal04aditya/arena-ml-security/actions/workflows/arena-ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

*"pytest for ML security."* Point ARENA at a classifier. It attacks the model with a
budget-limited, self-selecting set of published attacks and searches for the best combination
of defences. Every finding gets a 0–10 ML-Severity score and an OWASP ML Top 10 tag, and the
results come out as a CI gate, a report (JSON, SARIF, HTML, PDF) and a live dashboard.

**Research question.** Which common attacks hurt image, tabular and text classifiers most?
Which defences actually help? Can a budget-aware search find the worst case faster than a
fixed attack suite? Does a cheap scan rank models like a full evaluation?

> **Responsible use.** ARENA implements only attacks already published in the literature. It is
> meant for offline, defensive evaluation of models you own or are authorised to test, on public
> data.

---

## Contents
- [Project summary](#project-summary)
- [Results so far](#results-so-far)
- [For collaborators: where to pick up](#for-collaborators-where-to-pick-up)
- [Scope](#scope-what-can-it-evaluate)
- [Install](#install)
- [Quickstart](#quickstart)
- [Reproduce the paper](#reproduce-the-paper)
- [CI scanning](#ci-scanning)
- [How it works](#how-it-works)
- [Datasets, models and threats](#datasets-models-and-threats)
- [Repository layout](#repository-layout)
- [Known limitations](#known-limitations)
- [Testing](#testing)
- [Paper and submission plan](#paper-and-submission-plan)
- [Citation](#citation)

## Project summary

**Problem.** A classifier is usually released because its accuracy on clean test data is good. That says little about how it
behaves when inputs are manipulated, noisy or drifting, or when its training data was poisoned. Studies of these threats use
different models, budgets and metrics, so their results are hard to compare.

**What ARENA does.** It tests image, tabular and text classifiers under one protocol. It runs four threat families (evasion,
corruption, distribution shift, poisoning), keeps attacks realistic with data constraints, re-attacks every defence
adaptively, and gives each finding a 0–10 severity score that a CI pipeline can act on.

**What was studied.** Eight hypotheses were tested on 9 public datasets and 19 model–dataset pairs, 8 of them published
checkpoints. The exploratory run took about 39 hours on a laptop CPU. A larger full run (about 45 hours, partly on a laptop GPU)
then repeated the two parts the paper relies on, the scan study and the constraint study, with 5–10 seeds per model.

**What was found so far.**
- In the exploratory run one hypothesis was accepted, four were rejected and three are inconclusive. The full
  run tested H8 again and rejects it, but only just (see below).
- Bandit search needed no fewer queries than simply running a fixed attack suite.
- A cheap scan misses real problems. In the full run, 158 of 285 single scans at 10% of the reference budget passed a
  high-severity target.
- More budget does not fix that: at 100% it is still 160 of 285, because the cheap attacks are weaker. Text scans missed almost
  every high-severity target. On images the misses were all defended models close to the limit.
- A failing scan is good evidence: no scan in the full run wrongly failed a model at the `high` gate. The smaller laptop run had
  5 false fails out of 20 on text, all on one model whose small reference sample put it just under the limit.
- Data constraints matter more than the tool. On the same rows and budget, ART's default PGD flipped 51.7% of rows at 0.3σ,
  but none with a row that could exist. Projecting ART's output onto valid rows gave 6.5%, the same as ARENA. This replaces
  the earlier "0 of 5 against 53 of 53" comparison, which was not made on equal terms.
- Pass/fail at the `high` gate barely depends on the severity weights (at most 2 of 49 decisions change). At `medium` up to
  24 of 49 change.

**What is next.** The full run of the remaining experiments (H1–H7), a user study of the severity score, and submission of the paper
(see [Paper and submission plan](#paper-and-submission-plan)).

## Results so far

H1–H8 below come from the **exploratory fast run** on a laptop CPU. The full run has so far covered only the scan study (H8) and
the constraint study, so treat H1–H7 as preliminary. Hypotheses and thresholds were set before the runs that test them, with one disclosed exception:
the statistic for H6 was changed after a pilot run (see [PAPER.md](PAPER.md)).

| | Claim tested | Effect [95% CI] | Needed | Verdict (Holm) |
|---|---|---|---|---|
| H1 | Text models have the highest evasion severity | 2.458 [0.925, 3.841] | > 0.0 | **ACCEPT** |
| H2 | Adversarial training costs more clean accuracy on images than on tabular MLPs | 0.122 [−0.001, 0.336] | > 0.0 | INCONCLUSIVE |
| H3 | Input preprocessing loses most of its benefit under adaptive attack (benefit retained) | 0.851 [0.662, 0.921] | < 0.5 | REJECT |
| H4 | Evasion defences do not protect against poisoning, and vice versa | 0.135 [0.002, 0.327] | < 0.2 | INCONCLUSIVE |
| H5a | Boosted trees resist small-budget attacks better than an MLP | −0.049 [−0.085, −0.017] | > 0.0 | REJECT |
| H5b | Boosted trees fall to constraint-aware attacks | 0.185 [0.147, 0.229] | > 0.5 | REJECT |
| H6 | UCB needs at least 40% fewer queries than a fixed suite | −0.084 [−0.554, 0.120] | > 0.4 | REJECT |
| H7 | A max-bandit needs fewer queries than UCB | −0.026 [−0.377, 0.330] | > 0 and Holm p < 0.05 | REJECT |
| H8 | A scan at 10% of the budget ranks models like the reference (Kendall τ) | 0.598 [0.429, 0.772] | > 0.7 (CI lower bound) | INCONCLUSIVE |
| H8, full run | The same on 165 model runs | 0.609 [0.515, 0.699] | > 0.7 (CI lower bound) | REJECT |

Most predictions were not supported, and they are reported as such. H1 compares full TextAttack recipes with a small-budget
image attack, and H2 and H3 are each driven by one dataset. The full-run verdict for H8 is fragile: its interval ends just below 0.7
and treats seeds of one model as independent. Resampling the 25 base models instead gives [0.380, 0.812], which would be
inconclusive. The paper source in [paper/](paper/) discusses these limits.

## For collaborators: where to pick up

**State on 24 December 2026.** Code, tests, the paper draft and the final result files are all on `main`. The paper compiles to 6
pages including references (the SAFE-ML limit is 8 plus references).

1. Install as described under [Install](#install) and run the [tests](#testing).
2. Rebuild every table, figure and number in the paper from the stored results (seconds, no datasets needed):

   ```powershell
   arena paper-assets --run outputs/paper_v2/fast --full-run outputs/paper_v2/full --out outputs/paper_v2
   ```

3. Compile `paper/main.tex`, for example on Overleaf. Upload `paper/` and `outputs/paper_v2/` with the same folder layout. Do not
   type results into the text: every number is a macro from `outputs/paper_v2/results_macros.tex`.

| Still to do | Where |
|---|---|
| Full run of H1–H7 (GPU advised; long) | `arena reproduce --paper --full --resume --out outputs/paper_v2/full`; finished units are skipped |
| User study of the severity score (no responses yet) | kit from `scripts/`, analysis with `scripts/user_study_analyse.py` |
| Check the references marked `VERIFY` | `paper/references.bib` |
| Test the Docker build | `docker/` |
| Submit the paper, deadline 4 February 2027 | [Paper and submission plan](#paper-and-submission-plan) |

Do not edit code in `arena/` while a run is going, and keep a laptop on mains power: on battery the CPU can drop to a small fraction of
its speed. The registered hypotheses and thresholds in [PAPER.md](PAPER.md) must not be changed after seeing results.

## Scope: what can it evaluate?

| | Supported | Not supported |
|---|---|---|
| Task | **Classification** (binary and multi-class) | regression, detection, segmentation, ranking, LLM/generative models |
| Modality | images (NCHW in [0,1]), tabular (numeric + one-hot; `arena scan` also takes text columns), text (strings) | audio, video, graphs, time series (unless flattened to tabular) |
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

Then activate the environment, so that the `arena` command is found:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks the script, skip activation and type `.venv\Scripts\arena` instead of `arena`. On Linux, macOS or WSL2,
use `.venv/bin/python` and `source .venv/bin/activate`.

Optional extras: `onnx`, `tracking` (MLflow), `weasyprint` (HTML-to-PDF via GTK; ReportLab is the default PDF backend) and
`attacks` (Foolbox). The paper's pretrained models and text attacks need two more, installed under the shared pins:

```powershell
.venv\Scripts\python -m pip install -e ".[robustbench,textattack]" -c constraints.txt
```

Without an optional extra ARENA still runs, and reports the parts that need it as skipped.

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

**Try it on a sample project.** [examples/](examples/) has four complete ones: loan approval, fraud, spam text and digit images.

## Reproduce the paper

```powershell
arena reproduce --paper --fast --resume --out outputs/paper_v2/fast    # laptop CPU; can take days
arena reproduce --paper --full --resume --blocks fidelity --blocks constraints --out outputs/paper_v2/full  # scan and constraint studies, GPU advised
arena paper-assets --run outputs/paper_v2/fast --full-run outputs/paper_v2/full --out outputs/paper_v2  # figures, tables, LaTeX macros
```

Results are saved unit by unit, so `--resume` continues after an interruption. For a quick trial, add
`--only dataset=adult --only model=logreg --seed 0`. Run one ablation with `arena ablate <name>` (see `arena ablate --help`).

**Full run on a GPU.** Open [notebooks/full_run_gpu.ipynb](notebooks/full_run_gpu.ipynb) in
[Colab](https://colab.research.google.com/github/jaiswal04aditya/arena-ml-security/blob/main/notebooks/full_run_gpu.ipynb)
or Kaggle. It creates its own Python 3.11 environment, saves to persistent storage and resumes after a disconnect.

The results behind the paper are stored in [outputs/paper_v2/](outputs/paper_v2/) (`fast/` = exploratory laptop run, `full/` = full run);
datasets, models and logs are not. A run writes these files to its `--out` folder:

| File | Contents |
|---|---|
| `RESULTS.md` | Human-readable summary: baselines, H1–H8 verdicts with CIs, skipped runs |
| `hypotheses.json` | Verdicts, effects, CIs, raw and Holm-adjusted p-values, decision rules |
| `results_summary.csv` / `.tex` | Clean metric ± std, gap to published accuracy, worst-case severity |
| `findings.csv` | Every (model, threat, ε, seed) finding with severity components |
| `runs.csv` | One row per trained model (data source, sizes, timings) |
| `tables/`, `figures/` | Per-family severity, bandit strategies, scan fidelity, gate errors, poisoning resistance |
| `units/` | One JSON file per finished unit; `--resume` and `--export-only` read these |
| `arena_analysis.ipynb` | Analysis notebook (needs the `notebook` extra) |
| `paper_results.db`, `parquet/` | SQLite + Parquet store, every row keyed by config hash |

**Protocol.** Train/test splits are fixed (`split_seed=0`). The run seeds vary model
initialisation, data order and attack randomness. Preprocessing is fit on the training split
only. Attacks target initially-correct test samples. For the hypotheses, a pre-registered
decision rule is applied to 95% confidence intervals from a hierarchical bootstrap (resample
runs, then the attacked samples within each run): ACCEPT or REJECT only when the CI clears the
threshold, otherwise INCONCLUSIVE. H7 and H8 have their own registered rules, and Holm–Bonferroni corrects across all
hypotheses. See [PAPER.md](PAPER.md) for how each hypothesis is turned into
a measurable effect.

## CI scanning

```powershell
arena demo-ci                                  # builds a weak and a hardened demo model
arena scan --model outputs/ci_demo/weak_model.pkl --data outputs/ci_demo/demo_data.csv --fail-on high
```

`arena scan` exits non-zero if any finding is in the `--fail-on` band or above
(`none|low|medium|high|critical`), or if no attack could run on the model. It writes JSON, SARIF (for GitHub code scanning), HTML and
PDF. `.github/workflows/arena-ci.yml` runs lint, the tests and a fast scan on every push to `main`.

**See how a model breaks.** `arena explain` finds rows the model gets right and shows the smallest change found that fools it.
On a random forest trained on five numeric columns of Adult, it reports:

```text
18 of 60 correctly classified rows were fooled (at most 0.35 SD per feature)
  row 21: hours-per-week 48 -> 44: ">50K" becomes "<=50K"
  row 15: age 48 -> 53: "<=50K" becomes ">50K"
```

It also writes an HTML page with the features the attack relied on and accuracy against attack strength. Whole-number columns stay
whole, and `--immutable age` protects a column. The output contains rows from your CSV, so treat it like the data itself.

**Compare models before a release.** `arena compare` scans several models on the same rows and ranks them. With `--baseline` it exits
with code 1 when a new model is clearly weaker than the current one:

```powershell
arena explain --model outputs/ci_demo/weak_model.pkl --data outputs/ci_demo/demo_data.csv
arena compare --model outputs/ci_demo/weak_model.pkl --baseline outputs/ci_demo/hardened_model.pkl --data outputs/ci_demo/demo_data.csv
```

Every scan also writes `badge.svg` (the measured severity) and `summary.md`, which the CI workflow shows on the run page.

A passing scan is not proof of safety. In the full run, 55% of the scans at 10% of the reference budget passed a model that the
full evaluation rated high severity.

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
  and stays at, ≥95% of the worst case found by exhaustive search. Max-seeking bandits (UCB-max, threshold ascent,
  successive halving) are compared with UCB1 and round-robin on the same replayed rewards.
- **Blue team.** Defences are composable: adversarial training (FGSM-RS inside the training loop
  for PyTorch models), augmentation, randomized smoothing, input preprocessing (a deliberately
  weak control), robust trees, loss-based poison filtering and spectral signatures. An
  evolutionary search finds the Pareto front of robust accuracy, clean accuracy and latency.
- **ML-Severity (0–10).** `S = 10·(0.7·I + 0.3·E)`, where `E = mean(K, C, V)` (attacker
  knowledge, cost, visibility). `I` is the clipped relative drop in the task metric (macro-F1 on
  imbalanced data); for backdoors it is the attack success rate. `S = 0` when `I = 0`. Bands:
  low < 4, medium < 7, high < 9, critical ≥ 9. The component values are always shown next to
  the score, and a sensitivity analysis varies the weights by ±0.1 and ±0.2 and reports Kendall τ.
- **OWASP mapping.** Evasion → ML01, poisoning → ML02. Corruption and shift are tagged
  *non-adversarial robustness*.
- **Trade-Off Index.** `T = (RA_def − RA_base) / max(CA_base − CA_def, 0.5 pp)`, always reported
  with the raw values.

## Datasets, models and threats

| Modality | Datasets (real shift set) | Models |
|---|---|---|
| Tabular | Adult · Credit-Card Fraud (2nd half, chronological) · Bank Marketing (last 20%, chronological) | LogReg, XGBoost, Random Forest, MLP |
| Image | Fashion-MNIST · CIFAR-10 (CIFAR-10.1 v6) · GTSRB | compact ResNet-18, small ViT, CNN; RobustBench CIFAR-10 checkpoints (WRN-28-10, two robust ResNet-18s) |
| Text | IMDb (→SST-2) · SST-2 (→IMDb) · AG News | TF-IDF+LR; TextAttack DistilBERT and BERT checkpoints |

| Family | Attacks |
|---|---|
| Evasion, white-box | FGSM, PGD, BPDA+EOT (adaptive) |
| Evasion, black-box | Square, HopSkipJump (ART), transfer; text: TextAttack recipes (TextFooler, BAE, DeepWordBug), with simple built-in versions when TextAttack is not installed |
| Corruption | images: Gaussian noise, brightness, contrast, cutout · tabular: sensor noise, median replacement · text: typos, word drops |
| Shift | the real shift sets above ("not applicable" where none exists) |
| Poisoning | label flip (1–10% of training rows) and backdoor (0.01–5%), run through the victim's own defence pipeline |

Tabular attacks keep categoricals one-hot, integers integral and immutable features (e.g. age,
race, sex) unchanged. Text attacks cap the share of changed words and require a minimum
similarity. An attack that can't apply is logged "not applicable" with the reason.

## Repository layout

```
arena/
  core/             target adapters, config, metrics, results store
  data/             real loaders + constraint definitions (synthetic generators for tests only)
  models/           baseline trainers per modality; zoo.py (pretrained checkpoints)
  attacks/          evasion/, corruption/, shift/, poisoning/, adapters.py (ART, Foolbox, TextAttack)
  defences/         composable Defence implementations
  search/           bandit.py, evolution.py, selfplay.py
  scoring/          severity, trade-off index, statistics, per-family tables
  report/           templates, plots, SARIF, PDF
  scanner.py        the `arena scan` CI gate
  insight.py        `arena explain` and `arena compare`
  fidelity.py       cheap scan vs reference evaluation (H8)
  experiments.py    paper matrix, resumable runner, H1–H8 tests
  ablations.py      ablation studies
  paper_assets.py   paper figures, tables and LaTeX macros
  cli.py            command line
  dashboard/        Streamlit app
configs/    examples/ (sample projects)    notebooks/ (GPU run)    paper/ (LaTeX source)    scripts/    tests/    docker/
```

## Known limitations

- H1–H7, the severity-weight analysis and the CAA comparison come from the fast run: small samples and few seeds (see [Results so far](#results-so-far)).
- TextFooler uses TextAttack's SBERT encoder instead of USE, because TensorFlow conflicts with the pinned packages. The
  built-in text attacks use a fixed synonym list and are weaker, so severities from them are **lower bounds**.
- On some tabular models the backdoor trigger alone fools a clean model, so tabular poisoning severities are upper bounds.
- The CPU training schedules under-train the image models compared with published results. The
  gap is reported per row in `results_summary.csv`.
- Transformer checkpoints are frozen, so poisoning them is reported as "not applicable".
  Poisoning on text is measured on TF-IDF+LR.
- Query counting for BPDA charges gradient calls to the undefended base model.
- **Attack budget error in the first fast run (fixed).** Choosing which rows to attack was charged to the attack budget, so Square made
  about 10 of its 30 planned steps on the three RobustBench models. Those units were rerun on 25 December 2026: attack success at
  ε = 8/255 rose from 4–10% to 8–12%, and H1 went from 2.563 to 2.458 and stays ACCEPT. The old counting, run on the same computer,
  reproduced the old results exactly, so the change comes from the fix. The other Square runs lost about 10 of their 100 steps and were not
  rerun: on seed 0 of the six tabular models and Fashion-MNIST, the lost steps changed nothing at the perturbation size H1 uses. The
  CIFAR-10 and GTSRB ResNet-18 runs were not checked. Query totals stored for the older units still include the row selection.
- H1 compares attacks with different budgets: 30 Square steps per image on the RobustBench models, 100 on the others, and up to 500
  queries per text. White-box PGD breaks far more of the same images (28–100% at 8/255), so H1 is about these black-box budgets only.
- **Parts of the fast run were redone on 25 December 2026** after bug fixes: the credit-fraud backdoor units (the 5% rate relabels every
  fraud row, so it is now "not applicable" instead of severity 0), the defence search (some stacked defences were silently
  dropped) and self-play (its adaptive attack stopped after one step). They ran on a different computer, where networks train slightly
  differently, so undefended accuracies in the defence search moved a little too. No number used in the paper text changed.

## Testing

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ruff check arena tests scripts
```

Unit tests use explicit synthetic data so they run offline. The paper runner uses real data only.

## Paper and submission plan

The paper source is in [paper/](paper/) and the research design in [PAPER.md](PAPER.md). **The paper has not been submitted
yet.** Dates below were checked on the official pages on 22 December 2026; check them again before submitting.

| | Venue | Deadline | Format | Why |
|---|---|---|---|---|
| 1. Target | [SAFE-ML 2027](https://conf.researchr.org/home/icst-2027/safe-ml-2027), workshop at IEEE ICST 2027, San Sebastián, 17–21 May 2027 | **4 February 2027** (AoE) | IEEE, up to 8 pages plus references (short paper: 4) | About testing the security of ML systems; proceedings in the IEEE Digital Library |
| 2. Backup | [SiMLA 2027](https://easychair.org/cfp/SiMLA27), workshop at ACNS 2027, Egham, UK, 28 June – 1 July 2027 | 19 February 2027 | Springer LNCS, up to 20 pages, anonymous | Covers adversarial ML, poisoning and security testing of ML |
| 3. Full study | [TMLR](https://jmlr.org/tmlr/) (journal) | none (rolling) | TMLR template, anonymous | Judges whether the evidence supports the claims, so well-supported negative results can qualify; needs the full run of H1–H7 first |

The paper can be under review at only one of these at a time. [IEEE SaTML 2027](https://satml.org/call-for-papers/) closed on
29 September 2026 and [ACM AISec 2026](https://aisec.cc/) is over; their next editions are later options for the full study.

The draft compiles to 6 pages including references and labels the laptop results as exploratory. Before submission: check the
references marked `VERIFY`.

## Citation

```bibtex
@misc{arena2026,
  title  = {ARENA: Budgeted Red-Teaming of Image, Tabular and Text Classifiers, and When a Cheap Scan Can Be Trusted},
  author = {{ARENA authors}},
  year   = {2026},
  note   = {https://github.com/jaiswal04aditya/arena-ml-security}
}
```

## License

[MIT](LICENSE)

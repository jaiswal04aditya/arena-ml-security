# ARENA User Guide: how it works and how to use it

This guide is for anyone using ARENA for the first time: a teammate, a panel member or a
reviewer. Part A explains how ARENA works in plain words. Part B shows how to use it, step by
step. Part C explains how to read the results. For the technical summary see `README.md`, for
the research design see `PAPER.md`, and for the 10-minute panel demo see `DEMO.md`.

---

# Part A: How ARENA works

## 1. What ARENA is, in one paragraph

A normal test checks that a model gets the right answer on clean data. ARENA checks what
happens when someone or something tries to make the model fail. It plays two teams against your
model. The **red team** attacks it with published attacks: tiny pixel changes, edited words,
poisoned training rows, noisy sensors, drifted data. The **blue team** looks for the best set of
defences. Every weakness gets a **0–10 severity score**, like a CVSS score for software bugs, and
the result comes out as a report, a live dashboard and a pass/fail exit code for CI pipelines.
That is why we call it *"pytest for ML security"*.

## 2. What it can test

| | Supported |
|---|---|
| Task | Classification only (binary or multi-class) |
| Data types | Images, tabular data (rows and columns), text |
| Model types | scikit-learn, XGBoost, PyTorch, ONNX, Hugging Face text classifiers, or any function that returns class probabilities |

Regression, object detection, LLM chatbots, audio and video are **not** supported.

## 3. The pipeline, step by step

Every ARENA run goes through the same seven steps:

```
1 Load data ─► 2 Train or wrap model ─► 3 Red team attacks ─► 4 Score each weakness
                                                                     │
7 Report + CI gate ◄─ 6 Self-play: re-attack the defended model ◄─ 5 Blue team defends
```

1. **Load data.** ARENA downloads a real public dataset (for example Adult census, Fashion-MNIST
   or IMDb reviews) into `data_cache/` once, and splits it into train and test sets with a fixed
   seed so every run sees the same split. If the download fails, ARENA stops with an error. It
   never silently switches to fake data.
2. **Train or wrap the model.** ARENA either trains the model named in the config or wraps a
   model you give it. Wrapping puts every model behind one interface (a **Target**): "give me
   class probabilities", plus "give me gradients" if the model allows it, plus a counter of how
   many questions (queries) the attacker has asked.
3. **Red team attacks.** ARENA runs a portfolio of attacks (Section 4). Each pairing of an attack
   with a strength ε (epsilon) is called an **arm**. Instead of running every arm in full, a
   **UCB1 bandit** (Section 6) spends a fixed query budget on the arms that hurt the model most.
4. **Score each weakness.** Each successful attack becomes a **finding** with an ML-Severity
   score, a risk band (low, medium, high, critical) and an OWASP ML Top 10 tag (Section 7).
5. **Blue team defends.** An **evolutionary search** tries combinations of defences
   (Section 5). It keeps the ones that give the best balance of clean accuracy, robust accuracy
   and speed: the **Pareto front**.
6. **Self-play.** The attacker gets three rounds against the defended model. In each round it
   adapts to the defence. The key trick is **BPDA** (Section 5.1), which catches defences that
   only *look* strong.
7. **Report and CI gate.** ARENA writes JSON, SARIF, HTML and PDF reports, stores every number
   in a database, and (for `arena scan`) returns exit code 1 if any finding reaches the band you
   chose to fail on.

## 4. The attacks, in plain words

| Family | What the attacker does | Attacks in ARENA | Needs |
|---|---|---|---|
| **Evasion, white-box** | Changes the input slightly, using the model's own gradients to find the most damaging direction | FGSM (one step), PGD (many small steps), BPDA+EOT (adaptive, beats preprocessing and random defences) | Gradients (PyTorch models) |
| **Evasion, black-box** | Same goal, but can only see the output probabilities or label | Square (random square patches), HopSkipJump (walks along the decision boundary), transfer (attacks a copy and reuses the result), TextFooler, BAE and DeepWordBug for text (TextAttack recipes; simpler built-in versions if TextAttack is not installed) | Queries only |
| **Corruption** | Nobody attacks; the world is just messy | Images: noise, brightness, contrast, cutout. Tabular: sensor noise, missing values. Text: typos, dropped words | Nothing |
| **Distribution shift** | The model meets data from a slightly different source | CIFAR-10 → CIFAR-10.1, IMDb ↔ SST-2, older → newer rows for Bank and Fraud | A real shift set |
| **Poisoning** | The attacker sneaks bad rows into the training data | Label flip (wrong labels, 1–10% of the training rows) and backdoor (a hidden trigger, 0.01–5%) | A model ARENA can retrain |

**Epsilon (ε)** is the attacker's strength limit. For images it is the largest change allowed
per pixel: 8/255 means each pixel may move by at most about 3% of its range, which is invisible
to a person. For tabular data it is a fraction of each column's standard deviation (σ). For text
it is the share of words that may change.

**Constraints keep attacks realistic.** Tabular attacks never change immutable columns (age,
race, sex), keep one-hot categories valid and keep integer columns as whole numbers. Text attacks
limit how many words change and require the new sentence to stay similar to the old one.

If an attack cannot apply (for example a white-box attack on a model with no gradients), it is
logged as **"not applicable"** with the reason. It is never silently skipped.

## 5. The defences, in plain words

| Defence | Idea | Helps against |
|---|---|---|
| `adversarial_training` | Train on attacked examples (FGSM-RS inside the training loop) | Evasion |
| `augmentation` | Train on noisy and corrupted copies of the data | Corruption, some evasion |
| `randomized_smoothing` | Average predictions over many noisy copies of the input | Small evasion |
| `input_preprocessing` | Squeeze or blur the input before predicting | Looks strong against naive attacks; a **deliberately weak control** (see 5.1) |
| `robust_trees` | Tree models trained to be stable under small feature changes | Tabular evasion |
| `loss_poison_filter` | Drop training rows the model finds suspiciously hard | Label-flip poisoning |
| `spectral_signatures` | Find and remove backdoor rows by their hidden-feature signature | Backdoor poisoning |

Defences can be **stacked**, for example `augmentation + adversarial_training`. The blue team
searches over these stacks.

### 5.1 Why some defences only look safe (gradient masking and BPDA)

Some defences, like input preprocessing, do not make the model more robust. They just break the
gradient the attacker follows. A naive attack then fails and the model *looks* perfectly safe:
robust accuracy 1.00, severity 0.0. **BPDA** (Backward Pass Differentiable Approximation)
attacks through the defence by treating the broken step as if it were the identity when it
computes gradients. **EOT** (Expectation over Transformation) averages over randomness. In our
Fashion-MNIST self-play run, input preprocessing scored severity 0.0 against the naive attack and
2.0 against BPDA: a small weakness that the naive attack had missed. That is why ARENA re-attacks
with BPDA before it trusts such a defence.

### 5.2 Pareto front and Trade-Off Index

A defence that blocks every attack but drops clean accuracy from 90% to 50% is useless. The
search therefore keeps the **Pareto front**: the defence stacks where you cannot improve one goal
(robust accuracy, clean accuracy or latency) without hurting another. The report also gives a
**Trade-Off Index**:

```
T = (robust accuracy gained) / (clean accuracy lost, at least 0.5 percentage points)
```

A higher T means more robustness for each point of clean accuracy given up. The raw numbers are
always printed next to T.

## 6. How the red team chooses attacks (the UCB1 bandit)

Running every attack at every strength on every sample is slow. ARENA treats the arms like slot
machines. **UCB1** pulls each arm once on a small batch, then keeps pulling the arm with the
best "average damage + exploration bonus". Arms that hurt the model get more budget; weak arms
are dropped early. The `arena benchmark-bandit` command compares this with a fixed round-robin
suite. It counts the queries each needs before its recommended attack reaches 95% of the true
worst case, and keeps it there.

UCB1 looks for the attack with the best *average* damage. ARENA also has three strategies that look
for the *largest* damage (UCB-max, threshold ascent, successive halving). In our exploratory laptop
run, neither kind needed fewer queries than the fixed suite. With about a dozen arms, a fixed suite
is a good default.

## 7. How a weakness is scored (ML-Severity, 0–10)

```
S = 10 × (0.7 × I + 0.3 × E)        E = average of K, C and V
```

| Part | Meaning | Range |
|---|---|---|
| **I**, impact | How much the metric dropped, relative to clean. For a backdoor it is the attack success rate | 0–1 |
| **K**, knowledge | How little the attacker needs to know (black-box = high, white-box = low) | 0–1 |
| **C**, cost | How cheap the attack is to run | 0–1 |
| **V**, visibility | How hard the change is to notice | 0–1 |

If the attack changes nothing (I = 0), the score is 0, as in CVSS.

| Band | Score |
|---|---|
| none | 0 |
| low | below 4 |
| medium | 4 to below 7 |
| high | 7 to below 9 |
| critical | 9 and above |

**Worked example.** FGSM has K = 0.3, C = 0.95 and V = 0.85, so E = 0.70. Suppose it drops
accuracy from 0.85 to 0.40. Then I = (0.85 − 0.40) / 0.85 = 0.53 and
S = 10 × (0.7 × 0.53 + 0.3 × 0.70) = **5.8**, which is **medium**.

On imbalanced data (largest class more than 5 times the smallest, as in credit-card fraud) the
metric is **macro-F1** instead of accuracy, because accuracy can look high while the model
misses every fraud case.

**OWASP tags.** Evasion is tagged ML01 (input manipulation). Poisoning is tagged ML02 (data
poisoning). Corruption and shift are tagged *non-adversarial robustness*.

**Sensitivity check.** The weights 0.7 and 0.3 are a choice, so every report also varies them by
±0.1 and ±0.2 and reports Kendall τ: how much the ranking of findings changes. A τ near 1 means the
ranking does not depend on the exact weights.

## 8. How the research results are decided (H1–H8)

`arena reproduce --paper` tests eight hypotheses with decision rules fixed in advance (listed in
`PAPER.md`, which also discloses that the H6 statistic was changed after a pilot run). For each
one, ARENA computes an effect and a 95% confidence interval with a **hierarchical bootstrap**: it
resamples whole runs (seeds), then the attacked samples inside each run. The verdict rule:

- **ACCEPT** if the whole interval is on the hypothesised side of the threshold.
- **REJECT** if the whole interval is on the other side.
- **INCONCLUSIVE** if the interval crosses the threshold.

H7 and H8 have their own registered rules, and a **Holm correction** accounts for testing several
hypotheses at once. H8 asks a practical question: does a cheap scan rank models like a full
evaluation? The current results are in `README.md`. H1–H7 come from an exploratory laptop run. The scan
study (H8) and the constraint study were repeated in a larger full run.

Every result row stores the config hash and the exact library versions, so anyone can check
which code and settings produced it.

---

# Part B: How to use ARENA

## 9. Install (Windows, once)

You need Python 3.11. Open PowerShell in the project folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e ".[text,dev,notebook,dashboard]"
.venv\Scripts\arena --help
```

For the paper's pretrained models and text attacks, also run:

```powershell
.venv\Scripts\python -m pip install -e ".[robustbench,textattack]" -c constraints.txt
```

Without them ARENA still works and lists the parts it skipped.

The last command should list the commands and the design DECISIONS. On Linux, macOS or WSL2,
use `.venv/bin/` instead of `.venv\Scripts\`. With Docker:
`docker compose -f docker/docker-compose.yml up --build`, then open http://localhost:8501.

The examples below write `arena` for short. Either activate the environment first
(`.venv\Scripts\activate`) or type `.venv\Scripts\arena` each time.

## 10. Which command do I need?

| I want to… | Command | Time on a laptop CPU |
|---|---|---|
| See ARENA working, with no setup | `arena dashboard` | under 10 s (tabular), about a minute (image) |
| Check one of my own tabular models, pass/fail | `arena scan --model … --data …` | under a minute |
| See which small changes fool my model | `arena explain --model … --data …` | under a minute |
| Rank models, or block one that got weaker | `arena compare --model … --baseline … --data …` | under a minute |
| Train a baseline from a config | `arena train --config … --fast` | seconds to minutes |
| Attack it and get a severity report | `arena attack --config … --fast` | about 1–10 min |
| Find the best defences | `arena defend --config … --fast` | minutes |
| Run the full red-versus-blue arena | `arena arena --config … --fast` | about 10 min (image) |
| Reproduce the paper results | `arena reproduce --paper --fast --resume` | a day or more; can be stopped and resumed |
| Run one ablation study | `arena ablate <name>` | minutes to hours |
| Look at stored results | `arena show-results` | instant |
| Check the device and library versions | `arena info` | instant |

`--fast` uses small sample counts that suit a laptop. `--full` uses the paper protocol and is
much slower. Add `--seed N` to run one seed instead of all the seeds in the config.

## 11. Way 1: the live dashboard (easiest)

```powershell
arena dashboard
```

A browser opens at http://localhost:8501.

1. In the sidebar, pick a **Modality** (tabular, image or text), a **Dataset** and a **Model**.
2. Leave **Data** on **real**. Choose **synthetic** only if you have no internet and no cached
   data.
3. The **Bandit query budget** is how many questions the attacker may ask (default 10,000).
4. Click **Break this model live**.

You will see:
- a **live chart**: each point is one bandit pull, so you can watch it focus on the most
  damaging attacks;
- the **findings table**: each attack, its ε, its severity and band;
- the **Pareto front** of defence stacks;
- the **self-play chart** and a table comparing the naive attack with the adaptive (BPDA)
  attack.

## 12. Way 2: scan your own model (CI gate)

`arena scan` works with **tabular models saved with joblib or pickle** and a **CSV** file. The
CSV must hold the features plus the label column. Name the label with `--target-col`; otherwise
ARENA uses a column called `target`, then one called `label`, then the last column.

Try it on the built-in demo first:

```powershell
arena demo-ci
arena scan --model outputs/ci_demo/weak_model.pkl --data outputs/ci_demo/demo_data.csv --fail-on high --out outputs/scan_weak
echo $LASTEXITCODE
```

The exit code is **1** (blocked, maximum severity 7.25, high). Run the same command on
`hardened_model.pkl` and the exit code is **0** (passes, maximum severity 5.01, medium).

On your own model:

```powershell
arena scan --model path\to\my_model.joblib --data path\to\test.csv --target-col label --fail-on high --out outputs\my_scan
start outputs\my_scan\report.html
```

`--fail-on` takes `none | low | medium | high | critical`. The scan fails if no attack could run, or if any finding is in
that band **or higher**. Use `none` to only report and never fail.

Exit codes: **0** passed, **1** blocked by the gate, **2** the scan could not start (unknown `--fail-on` value, missing file
or column, empty cells, text columns the model cannot take). Labels can be any values the model was trained on, such as 0/1, 1/2 or yes/no.

If the model was trained on a table with column names, ARENA matches the CSV columns by name, so their order does not matter and
extra columns are ignored. Whole-number columns stay whole during attacks. Add `--immutable age` (repeatable) for columns an
attacker cannot change. Text columns such as a job type work if you saved the whole scikit-learn Pipeline, trained on a DataFrame, with its encoder. Attacks
leave them unchanged. By default 60 rows are attacked; use `--rows 400` or more when one class is rare, as in fraud data. Lines
starting with **Note** tell you when a result needs care, for example with very few rows or a model
that is no better than guessing.

### 12.1 See what fools the model

```powershell
arena explain --model outputs/ci_demo/weak_model.pkl --data outputs/ci_demo/demo_data.csv
start outputs\explain\explain.html
```

Each line is a row the model got right, and the smallest change found that makes it wrong. `--epsilon` sets the largest change per
feature, in standard deviations (default 0.35). The report also lists the features the attack relied on and how accuracy falls as
attacks get stronger. It contains rows from your CSV, so do not share it if the data is private.

### 12.2 Compare models

```powershell
arena compare --model outputs/ci_demo/weak_model.pkl --model outputs/ci_demo/hardened_model.pkl --data outputs/ci_demo/demo_data.csv
```

Models are ranked with the least severe first. With `--baseline current.pkl` the exit code is 1 if another model's maximum severity
is more than 0.5 above the baseline's (change this with `--max-increase`). The dashboard tab **Explain & Compare** does both without
the command line.

To run it in GitHub Actions, see `.github/workflows/arena-ci.yml`. It lints, runs the tests and
then runs a fast scan. Upload `report.sarif` to show the findings in GitHub code scanning.

## 13. Way 3: the full pipeline from a config file

Ready-made configs are in `configs/`:

| Config | Data | Model |
|---|---|---|
| `tabular_adult.yaml` | Adult census income | Logistic regression |
| `tabular_fraud.yaml` | Credit-card fraud (imbalanced) | XGBoost |
| `tabular_bank.yaml` | Bank marketing | Random forest |
| `image_fashion_mnist.yaml` | Fashion-MNIST clothing images | Compact ResNet-18 |
| `demo_fashion_mnist.yaml` | Same, smaller, for demos | Compact ResNet-18 |
| `image_cifar10.yaml` | CIFAR-10 photos | Small Vision Transformer (ViT) |
| `text_imdb.yaml` | IMDb movie reviews | TF-IDF + logistic regression |
| `text_ag_news.yaml` | AG News headlines | TF-IDF + logistic regression |

Run the steps in order:

```powershell
arena train  --config configs/tabular_adult.yaml --fast
arena attack --config configs/tabular_adult.yaml --fast
arena defend --config configs/tabular_adult.yaml --fast
arena arena  --config configs/tabular_adult.yaml --fast
arena show-results --table attack_results
```

Reports appear in `outputs/reports/<dataset>_<model>_s<seed>/` (from `attack`) and
`outputs/reports/arena_<dataset>_<model>_s<seed>/` (from `arena`).

### 13.1 What is in a config file

```yaml
experiment_name: tabular_adult
mode: fast                  # fast or full
device: auto                # auto picks CUDA, then MPS, then CPU
seeds: [42, 43, 44]         # one run per seed

data:
  name: adult               # dataset name
  modality: tabular         # tabular | image | text
  source: real              # real (default) or synthetic (offline tests only)
  max_train_samples: 800    # caps keep runs fast on a laptop
  max_test_samples: 300
  max_attack_samples: 60    # how many correctly classified test rows to attack

model:
  # tabular: logreg, xgboost, rf, mlp | image: resnet18, small_vit, cnn
  # text: tfidf_logreg, distilbert, bert
  name: logreg
  family: sklearn
  params: {max_iter: 500, C: 1.0}

attacks:                    # leave out to use the default portfolio for the modality
  - name: fgsm
    family: evasion
    access: white-box
    epsilons: [0.05, 0.1, 0.2]

scoring:
  impact_weight: 0.7        # weight of I in the severity formula
  exploitability_weight: 0.3
  sensitivity_delta: 0.1    # ± change used in the sensitivity check
  fail_on: high

output:
  dir: outputs
  db_path: outputs/arena_results.db
  reports_dir: outputs/reports
```

To test a different model or dataset, copy a config and change `data.name`, `model.name` and
the attack list. Every config is hashed. The hash is stored with every result, so changing any
setting produces a separate, traceable set of results.

## 14. Way 4: reproduce the paper

```powershell
arena reproduce --paper --fast --resume --out outputs/paper_v2/fast
arena paper-assets --run outputs/paper_v2/fast --out outputs/paper_v2
```

The first command runs the experiments. On our laptop they took about 39 hours in total. Every
finished unit is saved, so after an interruption the same command continues where it stopped. The
second command builds the figures, tables and LaTeX numbers.

For a quick trial on one model, use a separate folder:

```powershell
arena reproduce --paper --fast --out outputs/trial --only dataset=adult --only model=logreg --seed 0
```

For the full protocol on a GPU, open `notebooks/full_run_gpu.ipynb` in Colab or Kaggle.

Results go to the `--out` folder. Start with `RESULTS.md`: the baselines, the H1–H8 verdicts with
confidence intervals, and any runs that were skipped and why. Open `arena_analysis.ipynb` for
the charts.

## 15. Way 5: use it from Python with any model

Any model that returns class probabilities can be tested. Wrap it in a `CallableTarget`:

```python
import numpy as np
from arena.core.target import CallableTarget, Modality
from arena.data import load_dataset
from arena.core.config import DataConfig
from arena.scanner import evaluate_attack_portfolio

data = load_dataset(DataConfig(name="adult", modality="tabular"), seed=0)

my_model = ...  # anything with predict_proba(X) -> array of shape (n, n_classes)
target = CallableTarget(
    predict_proba_fn=my_model.predict_proba,
    modality=Modality.TABULAR,
    num_classes=2,
    constraints=data.constraints,   # keep attacks realistic for this dataset
    name="my_model",
)

findings = evaluate_attack_portfolio(
    target, data, attacks=["square", "corruption_suite"], seed=0
)
for f in findings:
    print(f["attack_name"], f["epsilon"], f["severity_score"],
          f["severity_band"], f["status"])
```

To test a model on **your own** text or images, start from `examples/spam_text.py` or `examples/digits_image.py`.

A model with no gradient function only gets black-box, corruption and shift attacks. To unlock
white-box attacks, pass `gradient_fn=`, or use the ready-made `PyTorchTarget`, `SklearnTarget`,
`XGBoostTarget`, `ONNXTarget` or `HuggingFaceTextTarget` in `arena/core/target.py`.

---

# Part C: Reading the results

## 16. Output files

| File | What it is | Who it is for |
|---|---|---|
| `report.html` | Readable report: clean score, findings table, charts | People |
| `report.pdf` | The same as a PDF | Sharing and printing |
| `report.json` | Every number, machine-readable | Scripts, dashboards |
| `report.sarif` | Findings in the GitHub code-scanning format | CI |
| `badge.svg`, `summary.md` | Severity badge and short summary (from `arena scan`) | GitHub README or pull request |
| `severity.png` | Severity bar per attack | Slides |
| `pareto.png` | Defence stacks: clean versus robust accuracy | Choosing a defence |
| `selfplay.png` | Robust accuracy and severity per self-play round | Showing the adaptive attack |
| `outputs/arena_results.db` | SQLite database of every run | `arena show-results`, SQL |
| `outputs/parquet/` | The same data for pandas or notebooks | Analysis |

## 17. Reading a finding

A typical row in the findings table:

| Attack | ε | Clean | Robust | I | K | C | V | Severity | Band | OWASP |
|---|---|---|---|---|---|---|---|---|---|---|
| pgd | 0.031 | 0.50 | 0.00 | 1.00 | 0.30 | 0.80 | 0.85 | 8.95 | high | ML01 |

Read it as: *"A white-box PGD attack, changing each pixel by at most 8/255, drops accuracy from
0.50 to 0.00. It is cheap and hard to see, so the severity is 8.95 (high, just below critical),
under OWASP ML01."* Check: E = (0.30 + 0.80 + 0.85) / 3 = 0.65, so S = 10 × (0.7 × 1.00 + 0.3 × 0.65) = 8.95.
Always look at the components as well as the score: they tell you **why** it scored high.

**Status values.** `ok` means the attack ran. `not_applicable` means it could not apply, and the
reason column says why (for example "no gradients" or "frozen checkpoint: poisoning N/A").

## 18. Inspecting stored results

```powershell
arena show-results                          # latest runs
arena show-results --table attack_results --limit 50
arena show-results --table defence_results
arena show-results --table selfplay_rounds
```

## 19. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `arena` is not recognised | The environment is not active. Run `.venv\Scripts\activate` or call `.venv\Scripts\arena` |
| `TypeError: ... make_metavar()` on `--help` | click 8.2 or newer is installed. Run `.venv\Scripts\python -m pip install "click<8.2"` |
| Error saying a dataset could not be loaded | No internet on the first run. Connect once (the data is then cached in `data_cache/`), or set `data.source: synthetic` for an offline smoke test |
| SSL or certificate errors when downloading | The Python certificate store is broken. Run `.venv\Scripts\python -m pip install --force-reinstall certifi` |
| Image runs are slow | Expected on a CPU. Use `--fast` and `demo_fashion_mnist.yaml`. A GPU is used automatically if present |
| Image accuracy is lower than published | CPU training schedules are short. The gap is reported in `results_summary.csv` |
| Text attacks show 0% success | The built-in word list is small, so its severities are lower bounds. Install the `textattack` extra (Section 9) to use the published recipes |
| The dashboard does not open | Open http://localhost:8501 yourself, or check that port 8501 is free |
| `arena scan` fails on an image or text model | `scan` is for tabular pickles. Use the Python API (Section 15) or the dashboard |

## 20. Glossary

| Term | Meaning |
|---|---|
| Arm | One (attack, ε) pair the bandit can choose |
| BPDA | An adaptive attack that gets through non-differentiable defences |
| Clean accuracy | Accuracy on normal, unattacked test data |
| Config hash | A fingerprint of every setting, stored with each result |
| EOT | Averaging gradients over a defence's randomness |
| ε (epsilon) | The attacker's strength limit |
| Finding | One measured weakness, with its severity and components |
| Macro-F1 | The average F1 over classes, used when the classes are imbalanced |
| Pareto front | The defence stacks that cannot be improved on one goal without losing on another |
| Robust accuracy | Accuracy on attacked inputs |
| SARIF | The standard file format for security findings in code scanning |
| Self-play | Defend, then re-attack, for three rounds |
| Target | ARENA's wrapper around any model |
| UCB1 | A bandit rule that balances trying new arms against reusing damaging ones |

> **Responsible use.** ARENA implements only attacks already published in the literature, for
> offline, defensive evaluation of models you own or are authorised to test, on public data.

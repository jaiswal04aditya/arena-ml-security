# Panel demo runbook (about 10 minutes)

Every step below was run on this laptop (CPU only), with the times shown. The demo has three
live parts and one pre-computed part: run the heavy parts before the panel and show their
outputs.

## The day before

```powershell
cd "A:\MAJOR PROJECT"
.venv\Scripts\arena --help                       # sanity check: prints commands + DECISIONS
.venv\Scripts\arena demo-ci                      # builds weak + hardened demo models (seconds)
```

These should already exist on the demo laptop:

- `outputs/paper_v2/fast/RESULTS.md` and `outputs/paper_v2/fast/arena_analysis.ipynb`
- `outputs/paper_v2/figures/severity_heatmap.png`
- `outputs/reports/arena_fashion_mnist_resnet18_s0/report.html` (plus `selfplay.png` in the same folder)

Only if one is missing, make it again. **The paper run takes more than a day**, so don't start it the night before:

```powershell
.venv\Scripts\arena reproduce --paper --fast --resume --out outputs/paper_v2/fast      # about 39 h in total, resumable
.venv\Scripts\arena paper-assets --run outputs/paper_v2/fast --out outputs/paper_v2    # figures and tables
.venv\Scripts\arena arena --config configs/demo_fashion_mnist.yaml --fast             # image arena report (~10 min)
```

All datasets are cached in `data_cache/`, so the demo needs **no internet**.

## Live demo script

### 1. The problem (30 s, no typing)
> "ML models fail in ways normal tests don't catch: tiny input changes, poisoned training data,
> data drift. ARENA is *pytest for ML security*: point it at a classifier and it attacks it,
> scores every weakness 0–10, finds the best defence, and fails the CI build if the model is
> too weak."

### 2. CI gate: weak model fails, hardened model passes (1 min, live)
```powershell
.venv\Scripts\arena scan --model outputs/ci_demo/weak_model.pkl --data outputs/ci_demo/demo_data.csv --fail-on high --out outputs/scan_weak
echo $LASTEXITCODE          # 1  -> build blocked (max severity 7.25, HIGH)
.venv\Scripts\arena scan --model outputs/ci_demo/hardened_model.pkl --data outputs/ci_demo/demo_data.csv --fail-on high --out outputs/scan_hard
echo $LASTEXITCODE          # 0  -> build passes (max severity 5.01, MEDIUM)
start outputs\scan_weak\report.html
```
Point out the severity components (I, K, C, V) next to each score, the OWASP tag (ML01 for
evasion; noise tests are tagged non-adversarial), and that a SARIF file is produced for GitHub code scanning.

### 2b. Show exactly what fools it (30 s, live)
```powershell
.venv\Scripts\arena explain --model outputs/ci_demo/weak_model.pkl --data outputs/ci_demo/demo_data.csv
start outputs\explain\explain.html
```
> "This is not just a score. Here is a row the model gets right, and the small change that makes it wrong."

The dashboard tab **Explain & Compare** shows the same for the weak and the hardened model side by side.

### 3. "Break this model live" dashboard (3 min, live)
```powershell
.venv\Scripts\arena dashboard            # opens http://localhost:8501
```
1. Modality **tabular**, dataset **adult**, model **logreg**, Data **real** → click
   **Break this model live** (under 10 s). Narrate the live chart: "each dot is one attack the
   bandit chose; it spends its query budget on the arms that hurt the model most."
2. Switch to modality **image**, **fashion_mnist**, **cnn** → run again (about a minute). Show the
   **Pareto front** (clean vs robust accuracy per defence combination) and the **self-play
   chart**.

On Adult the search may recommend input preprocessing. If asked, say it was attacked adaptively and that the gap to
adversarial training is one or two of 60 samples, so it is not a meaningful win.

### 4. The self-play story (1 min, pre-computed image arena report)
Open `outputs/reports/arena_fashion_mnist_resnet18_s0/report.html` and `selfplay.png`. The
saved report shows these rounds (a new run can differ, so read the numbers from the report):

| Round | Defence | Attacker | Robust accuracy | Severity |
|---|---|---|---|---|
| 1 | none | naive | 0.55 | 5.3 (medium) |
| 2 | input preprocessing | naive | 0.95 | 2.7 ← "looks safe" |
| 2 | input preprocessing | **adaptive (BPDA)** | 0.88 | 2.6 ← the adaptive attacker breaks more than twice as many images |
| 3 | adversarial training + smoothing | adaptive | 0.97 | 2.0 |

> "A naive attacker breaks 5% of the images behind this defence. An attacker who knows about it breaks 12%, so ARENA re-attacks
> a defence before trusting it. The severity stays about the same because the adaptive attack needs inside knowledge of the
> model, which lowers its score. The drop is modest, and our H3 result agrees: preprocessing kept most of its benefit
> under our adaptive attack, which uses few steps. A stronger attack could change that."

### 5. Research results (2 min, pre-computed)
Open `outputs/paper_v2/fast/RESULTS.md` (or the notebook in the same folder). Show:
- clean baselines on **real** data, e.g. Adult LR 0.857 vs 0.85 published. The image models trained on
  the laptop are well below published accuracy (CIFAR-10 0.53 vs 0.93); say so before the panel asks;
- the H1–H8 table: effect, 95% CI, and an ACCEPT / REJECT / INCONCLUSIVE verdict. One is accepted (H1), four are rejected (H3, H5, H6, H7)
  and three are inconclusive (H2, H4, H8). The rules were fixed before the runs that test them, except that the H6 statistic was changed
  after a pilot run;
- `outputs/paper_v2/figures/severity_heatmap.png`: the worst severity per model and threat family.

> "We report negative results honestly: a verdict is only ACCEPT or REJECT when the confidence
> interval clears the threshold. H1 to H7 come from an exploratory laptop run. The larger full run repeated the scan study
> and the constraint study; it rejects H8, but only just."

## Backup plan
- Dashboard slow? Use the **synthetic** data option (runs offline in seconds), or show the
  pre-computed report HTML.
- No terminal access? `python scripts/demo.py` runs the arena + both CI scans in about 10 s and
  prints the pass/fail.

## Likely panel questions

| Question | Short answer |
|---|---|
| Does it work for any model? | Any **classifier** (image, tabular or text) via adapters for scikit-learn, XGBoost, PyTorch, ONNX, Hugging Face, or any `predict_proba` function. Not regression, detection, segmentation or LLM/generative models. |
| Are the attacks real? | Only published attacks: FGSM, PGD, Square, HopSkipJump (ART reference implementation), BPDA+EOT, the TextAttack recipes TextFooler, BAE and DeepWordBug, label flip and backdoor. |
| Why trust the severity score? | It is CVSS-style and transparent: the components are always shown, a weight-sensitivity analysis is run (Kendall τ), and the score is 0 when there is no impact. |
| Is it fair to defences? | Yes: defences retrain on the baseline's own schedule, and defences that transform the input are attacked adaptively (BPDA). |
| What's new vs ART / TextAttack? | Those are attack libraries. ARENA adds one cross-modality severity score, budget-aware attack selection (bandit), defence search, self-play and a CI gate. It also measures how far a cheap scan can be trusted. Its gradient attacks are not stronger than ART's: with the same projection onto valid rows, both give the same result. |
| Did the bandit help? | No. UCB1 needed as many queries as a fixed suite (H6 rejected), and max-seeking bandits did no better (H7 rejected). With about a dozen arms, a fixed suite is a good default. |
| If the CI gate passes, is the model safe? | No. In the full run, 158 of 285 scans at 10% of the reference budget passed a high-severity model, and more budget did not help. A passed scan is not proof. A failed scan is good evidence: none was wrong at the `high` gate in the full run. |
| Limitations? | Small samples and few seeds for H1–H7, CPU-scale image training, frozen transformer checkpoints (no poisoning), and an adaptive attack with few steps. The severity score has not been validated with people yet. |

# Panel demo runbook (about 10 minutes)

Every step below was run on this laptop (CPU only), with the times shown. The demo has three
live parts and one pre-computed part: run the heavy parts before the panel and show their
outputs.

## The day before

```powershell
cd "A:\MAJOR PROJECT"
.venv\Scripts\arena --help                       # sanity check: prints commands + DECISIONS
.venv\Scripts\arena demo-ci                      # builds weak + hardened demo models (seconds)
.venv\Scripts\arena reproduce --paper --fast     # paper results (hours: run it overnight)
.venv\Scripts\arena arena --config configs/demo_fashion_mnist.yaml --fast   # image arena report (~10 min)
```

Check that these exist: `outputs/paper/RESULTS.md`, `outputs/paper/arena_analysis.ipynb` and
`outputs/reports/arena_fashion_mnist_resnet18_s0/report.html` (plus `pareto.png` and
`selfplay.png` in the same folder).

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
echo $LASTEXITCODE          # 1  -> build blocked (max severity 7.00, HIGH)
.venv\Scripts\arena scan --model outputs/ci_demo/hardened_model.pkl --data outputs/ci_demo/demo_data.csv --fail-on high --out outputs/scan_hard
echo $LASTEXITCODE          # 0  -> build passes (max severity 2.92, LOW)
start outputs\scan_weak\report.html
```
Point out the severity components (I, K, C, V) next to each score, the OWASP tag (ML01 or
ML02), and that a SARIF file is produced for GitHub code scanning.

### 3. "Break this model live" dashboard (3 min, live)
```powershell
.venv\Scripts\arena dashboard            # opens http://localhost:8501
```
1. Modality **tabular**, dataset **adult**, model **logreg**, Data **real** → click
   **Break this model live** (about 8 s). Narrate the live chart: "each dot is one attack the
   bandit chose; it spends its query budget on the arms that hurt the model most."
2. Switch to modality **image**, **fashion_mnist**, **cnn** → run again (about 40 s). Show the
   **Pareto front** (clean vs robust accuracy per defence combination) and the **self-play
   chart**.

### 4. The self-play story (1 min, pre-computed image arena report)
Open `outputs/reports/arena_fashion_mnist_resnet18_s0/report.html` and `selfplay.png`. On a
practice run, the rounds looked like this:

| Round | Defence | Attacker | Robust accuracy | Severity |
|---|---|---|---|---|
| 1 | none | naive | 0.49 | 5.7 (medium) |
| 2 | input preprocessing | naive | 1.00 | 0.0 ← "looks perfectly safe" |
| 2 | input preprocessing | **adaptive (BPDA)** | 0.98 | 2.0 ← the adaptive attacker finds a way through |
| 3 | adversarial training + smoothing | adaptive | 0.95 | 1.9 |

> "A defence that only *hides* gradients looks perfect against a naive attacker. ARENA always
> re-attacks adaptively, so it can't be fooled by that, and neither can its defence search."

### 5. Research results (2 min, pre-computed)
Open `outputs/paper/RESULTS.md` (or the notebook). Show:
- clean baselines on **real** data, matching published figures (e.g. Adult: LR 0.849 vs 0.85);
- the H1–H6 table: effect, 95% CI, and an ACCEPT / REJECT / INCONCLUSIVE verdict decided by a
  rule fixed in advance;
- the severity heatmap (threat family × modality).

> "We report negative results honestly: a verdict is only ACCEPT or REJECT when the confidence
> interval clears the threshold."

## Backup plan
- Dashboard slow? Use the **synthetic** data option (runs offline in seconds), or show the
  pre-computed report HTML.
- No terminal access? `python scripts/demo.py` runs the arena + both CI scans in about 10 s and
  prints the pass/fail.

## Likely panel questions

| Question | Short answer |
|---|---|
| Does it work for any model? | Any **classifier** (image, tabular or text) via adapters for scikit-learn, XGBoost, PyTorch, ONNX, Hugging Face, or any `predict_proba` function. Not regression, detection, segmentation or LLM/generative models. |
| Are the attacks real? | Only published attacks: FGSM, PGD, Square, HopSkipJump (ART reference implementation), BPDA+EOT, TextFooler/DeepWordBug-style, label flip and backdoor. |
| Why trust the severity score? | It is CVSS-style and transparent: the components are always shown, a weight-sensitivity analysis is run (Kendall τ), and the score is 0 when there is no impact. |
| Is it fair to defences? | Yes: defences retrain on the baseline's own schedule, and masking defences are attacked adaptively (BPDA). |
| What's new vs ART / TextAttack? | Those are attack libraries. ARENA adds one cross-modality severity score, budget-aware attack selection (bandit), defence search, self-play and a CI gate. |
| Limitations? | Lexicon-based text attacks (so text severity is a lower bound), CPU-scale image training, and frozen transformer checkpoints. All are listed in RESULTS.md. |

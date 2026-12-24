# Paper plan

This document covers what the paper claims, which experiment supports each claim, how each
hypothesis is tested, and what still has to be done before submission. Numbers are not repeated
here. They come from `outputs/paper_v2/<run>/RESULTS.md` and the generated tables, which
`arena reproduce --paper` and `arena paper-assets` regenerate; the paper source is `paper/main.tex`.

## Positioning

ARENA is a **research artifact with a usable tool attached**: the paper is the contribution, and
the tool is what makes it reproducible. It is written up as an empirical benchmark/evaluation
paper, not as a product or a new attack.

Working title: *ARENA: Budgeted Red-Teaming of Image, Tabular and Text Classifiers, and When a Cheap
Scan Can Be Trusted*.

### Contributions (what we can defend)
1. **A cross-modality threat model and benchmark.** One target interface, constraint handling and a
   0–10 ML-Severity score reported per threat family (evasion, corruption, shift, poisoning) for
   image, tabular and text classifiers on public data, with published checkpoints (RobustBench,
   TextAttack) whose clean accuracy is reproduced, and CPU-trained models whose gap is reported.
2. **Red-teaming as a max-bandit.** Mean-seeking (UCB1) and max-seeking (UCB-max, Threshold Ascent,
   successive halving) strategies compared on identical replayed rewards: queries to reach and hold
   95% of the exhaustive worst case, anytime curves, win rates (H6, H7).
3. **Scan fidelity of budgeted CI scans.** Kendall τ between scans at 1–25% of a reference budget
   (AutoAttack, TextAttack, exhaustive constrained sweeps) and the reference, across a zoo of 20+
   models, with CI-gate false-pass and false-fail rates (H8).
4. **Defence transfer under adaptive evaluation.** BPDA+EOT re-attack of preprocessing defences (H3)
   and cross-family transfer that is only claimed when each defence passes its own-threat diagonal
   control (H4).

Supporting the claims: pre-registered hypotheses (H1–H8) with fixed statistics and decision rules,
hierarchical-bootstrap CIs, INSUFFICIENT DATA below 3 seeds, Holm correction, and every negative or
inconclusive result reported. The CI gate (`arena scan`, SARIF) is tooling, not a contribution.

### What we do NOT claim
- A new attack or defence.
- That ML-Severity is calibrated to real-world harm. It is a transparent, reproducible ranking
  aid; the components and a weight-sensitivity analysis (Kendall τ) are always reported.
- State-of-the-art robustness numbers. The CPU-scale models are under-trained and the gap to
  published accuracy is reported.

## Hypotheses and how each is tested

The decision rule is the same for all of them: ACCEPT only if the whole 95% CI lies on the
hypothesised side of the threshold, REJECT if it lies wholly on the other side, otherwise
INCONCLUSIVE. Bootstrap: resample runs (dataset × model × seed), then the attacked samples
within each run.

| H | Claim | Effect statistic | Threshold |
|---|---|---|---|
| H1 | Text has the highest evasion severity at equal visibility | S_text − max(S_image, S_tabular); black-box evasion at the standard budget (image 8/255 Square, tabular 0.1σ Square, text ≤10% words) | > 0 |
| H2 | Adversarial training costs more clean accuracy on images than on tabular MLPs | drop_image − drop_tabular, with drops paired per test sample | > 0 |
| H3 | Preprocessing loses most of its benefit under adaptive attack | benefit(BPDA) / benefit(oblivious PGD), on the same samples | < 0.5 |
| H4 | Evasion defences barely help against poisoning, and vice versa | max(P(AT→backdoor), P(spectral→PGD)), where P is protection on the impact scale; diagonal controls reported | < 0.2 |
| H5a | GBDTs resist small-budget attacks better than an MLP | impact_MLP − impact_XGB, same Square attack at 0.05σ | > 0 |
| H5b | …but fall to constraint-aware attacks | XGB impact, constraint-aware Square at 0.3σ | > 0.5 |
| H6 | UCB needs ≥40% fewer queries than the fixed suite | 1 − mean(q_UCB) / mean(q_RR); a run that never reaches the target is charged the full budget | > 0.4 |

### Pre-registered additions: H7 and H8 (registered 2026-12-20, before the runs that test them)

The git commit that adds this section is the pre-registration record. Neither the full-mode run
nor the fast-mode maxbandit/fidelity units had been run when it was committed.
**Disclosure:** during development, single smoke runs of the Phase D replay benchmark were seen on
adult/MLP and adult/LR (model seed 0, 5 replay seeds). The H7 strategies and decision rule below
were fixed beforehand; nothing was chosen from those runs.

**H7: A max-bandit strategy finds the worst case with fewer queries than UCB1 on the mean.**
- Data: the Phase D `maxbandit` replay runs on every target in the matrix (model seed 0, replay
  seeds 0–4). The full-mode run is confirmatory; the fast-mode run is exploratory.
- Unit: one (target, replay seed) pair. q = queries until the recommended arm's true severity
  reaches and holds ≥ 95% of the exhaustive worst case; never reaching it is charged the full budget.
- For each max strategy S ∈ {threshold_ascent, ucb_max, successive_halving_max}: pooled reduction
  R_S = 1 − Σq_S / Σq_ucb1_mean, and a one-sided paired Wilcoxon signed-rank test (alternative:
  q_S < q_ucb1_mean; zero differences dropped). Holm correction over the three p-values.
- **ACCEPT** if at least one S has R_S > 0 and a Holm-adjusted p < 0.05. **REJECT** if every S has
  R_S ≤ 0. Otherwise **INCONCLUSIVE**. The reported effect is R_S for the strategy with the smallest
  adjusted p, with a bootstrap 95% CI over targets. H7's p-value in the global Holm correction
  (H1–H8) is that smallest adjusted p.

**H8: A cheap scan at 10% of the reference budget ranks models like the reference evaluation.**
- Model zoo: every Phase E fidelity model (≥ 20 across modalities: Phase B checkpoints, CPU-trained
  models across seeds, and defended variants).
- Reference test-time severity per model: images = AutoAttack (standard, L∞ 8/255) + corruption +
  real shift; tabular = an exhaustive constraint-aware sweep (all evasion attacks × ε grid at a high
  query budget) + corruption + shift; text = TextAttack recipes at full budget on the fixed sample
  set + corruption + shift. Severity = the worst over these, with S = 10(0.7 I + 0.3 E).
- Scan: the cheap arm set (the same ε caps as the reference), replayed with a budget of 10% of that
  model's reference queries, using the Phase D strategy with the highest mean anytime AUC in the
  fast-mode run (rule fixed now, applied automatically). Scan severity = the mean observed severity of
  the recommended arm, averaged over replay seeds 0–4.
- Statistic: Kendall τ-b between scan and reference severities across all models (modalities
  pooled), test-time scope. 95% CI: percentile bootstrap over models (2,000 resamples).
- **ACCEPT** if the CI lower bound > 0.7; **REJECT** if the CI upper bound < 0.7; else
  **INCONCLUSIVE**. The p-value for the global Holm correction is the bootstrap proportion of τ ≤ 0.7.
- Secondary, reported but not tested: other budgets (1/5/25%), round_robin, per family and per
  modality, top-1 agreement, recall of the reference's worst finding, CI-gate false-pass and
  false-fail rates at the `high` band.

## Threats to validity (write these into the paper)

- **Internal.**
  - The text attacks are lexicon-based variants of TextFooler and DeepWordBug, so text severity
    is a lower bound. This biases H1 *against* acceptance.
  - Only 3 seeds. The inner bootstrap over samples narrows the CIs, but the run-to-run variance
    is visible in the per-seed std.
  - FGSM-RS adversarial training is a cheap stand-in for multi-step PGD training.
- **Construct.**
  - "Equal visibility" across modalities is an operational choice (the standard budget for each
    modality), not a measured perceptual equivalence.
  - The severity weights (0.7/0.3) are a design choice; the sensitivity analysis shows how
    rankings move when they change.
- **External.**
  - The models are small and run on CPU, the data are subsampled in fast mode, and the
    transformers are frozen published checkpoints.
  - Shift sets are only where a real one exists: CIFAR-10.1, IMDb↔SST-2, and chronological
    splits for Bank and Fraud.
- **Conclusion.** Eight hypotheses are tested. Raw verdicts use 95% CIs per hypothesis; Holm-adjusted
  verdicts over H1–H8 are reported side by side (Phase F).
- **H6 statistic.** The ratio of means was adopted after a one-seed pilot in which the earlier mean of
  per-run ratios was dominated by a single run; both statistics are reported (secondary, post hoc).

## Before submission (checklist)

Done (research-upgrade branch):
- [x] Measurement bugs fixed: integer rounding broke the tabular ε ball; training-range clipping
      dragged rows; imbalanced models use validation-tuned thresholds (Phase A).
- [x] Resumable, filterable `arena reproduce` with per-unit timing (Phase A).
- [x] Published checkpoints: 3 RobustBench CIFAR-10 models (clean accuracy reproduced exactly on the
      full test set) and 5 TextAttack text models (within 1 point) (Phase B).
- [x] TextAttack recipes (TextFooler, BAE, DeepWordBug) behind `TextAttackAdapterAttack`; USE replaced
      by TextAttack's SBERT encoder (TensorFlow conflicts with the pinned stack), labelled per finding.
- [x] Per-family severity, poisoning resistance, severity guards, ±0.1/±0.2 weight sensitivity (Phase C).
- [x] Max-bandit strategies and replay benchmark (Phase D); H7/H8 pre-registered before their runs.
- [x] Scan-fidelity study with AutoAttack/TextAttack references (Phase E).
- [x] H6 secondary statistics, Holm over H1–H8, adaptive seeds, effect sizes with CIs (Phase F).
- [x] Tool comparison (ART defaults, Giskard; Counterfit not installable on Python 3.11) (Phase G).
- [x] Ablations incl. multi-step PGD adversarial training vs FGSM-RS (Phase H).
- [x] Severity-validation user-study kit (Phase I); no participant data collected yet.
- [x] Figures and tables generated by `arena paper-assets`; `paper/main.tex` with `\input` tables.
- [x] Artifact: Dockerfile, `CITATION.cff`, `scripts/make_release.py`, `artifact.json`,
      `scripts/check_reproducible.py`.
- [x] Full-mode scan study (H8) and constraint study, 5–10 seeds per model (24 December 2026). H8: REJECT by the registered rule,
      τ = 0.609 [0.515, 0.699]. Secondary (post hoc), because seeds of one model are not independent: resampling the 25 base models
      gives [0.380, 0.812], which would be INCONCLUSIVE.
- [x] `paper/main.tex` compiles (Tectonic): 6 pages including references.

Remaining:
- [ ] Run the rest of the confirmatory full-mode protocol (H1–H7) on a GPU (`notebooks/full_run_gpu.ipynb`), then
      `arena reproduce --paper --full --out outputs/paper_v2/full --export-only` and
      `arena paper-assets --run outputs/paper_v2/fast --full-run outputs/paper_v2/full`.
- [ ] Collect the user-study responses and run `scripts/user_study_analyse.py`.
- [ ] Verify the references marked `VERIFY` in `paper/references.bib`.
- [ ] Fill in authors (after double-blind review) in `CITATION.cff` and the README citation.

## Venue fit

Empirical security-of-ML evaluations with an open artifact usually fit:
- **IEEE SaTML** (Secure and Trustworthy ML): the best fit for the full study.
- **ACM AISec** (workshop at CCS): a good first venue for a shorter version.
- **NeurIPS Datasets & Benchmarks track**: if the framing leans on the cross-modality benchmark.

The current target is **SAFE-ML 2027** (workshop at IEEE ICST, deadline 4 February 2027), because the 2027 SaTML deadline
has passed. Deadlines, formats and the backup venues are in the README, under "Paper and submission plan".

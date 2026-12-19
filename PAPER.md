# Paper plan

This document covers what the paper claims, which experiment supports each claim, how each
hypothesis is tested, and what still has to be done before submission. Numbers are not repeated
here. They come from `outputs/paper/RESULTS.md`, which `arena reproduce --paper` regenerates.

## Positioning

ARENA is a **research artifact with a usable tool attached**: the paper is the contribution, and
the tool is what makes it reproducible. It is written up as an empirical benchmark/evaluation
paper, not as a product or a new attack.

Working title: *ARENA: Budget-Aware Red/Blue Evaluation of Image, Tabular and Text Classifiers*.

### Contributions (what we can defend)
1. **One threat model across three modalities.** The same target interface, constraint handling
   and 0–10 ML-Severity score for evasion, corruption, shift and poisoning on image, tabular and
   text classifiers, all on real public data. This makes results comparable across modalities;
   most prior work studies one modality at a time.
2. **Budget-aware red-teaming as best-arm identification.** A UCB1 bandit over (attack, ε) arms,
   evaluated against a fixed round-robin suite. The metric is queries until the recommended
   arm's true severity reaches and holds ≥95% of the exhaustive worst case (H6).
3. **An empirical study with pre-registered hypotheses (H1–H6).** Each hypothesis has a fixed
   effect statistic, a threshold and a decision rule, with hierarchical-bootstrap CIs. Negative
   and inconclusive results are reported as such.
4. **Cross-family defence transfer under faithful evaluation.** The victim's defence pipeline is
   re-run on poisoned data, and preprocessing defences are evaluated against BPDA+EOT adaptive
   attacks (H3, H4).
5. **Open, CI-ready tooling.** `arena scan` turns the evaluation into a SARIF-emitting CI gate.
   This is secondary in the paper; it belongs in a short "tooling" section or the appendix.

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
- **Conclusion.** Six hypotheses are tested. The CIs are reported at 95% per hypothesis with no
  multiplicity correction, so readers should treat borderline verdicts with care. A
  Bonferroni-adjusted 99.2% CI is easy to add if a reviewer asks.

## Before submission (checklist)

- [ ] Run `arena reproduce --paper --full` (1000 attacked samples). Use a GPU if one is available
      so the image models train to near-published accuracy.
- [ ] Replace the lexicon text attacks with the TextAttack recipes (counter-fitted embeddings +
      USE) behind `TextAttackAdapterAttack`, or keep the lexicon versions and state the lower-bound
      caveat prominently.
- [ ] Add multi-step PGD adversarial training as an ablation of FGSM-RS for H2.
- [ ] Increase the seeds to 5 for the configurations whose CIs straddle a threshold.
- [ ] Figures: severity heatmap (threat × modality), Pareto fronts, self-play rounds, bandit
      queries-to-95% curves. These are generated by the notebook and `arena/report/plots.py`.
- [ ] Artifact appendix: exact commands, hardware, runtime and `library_versions` from
      `hypotheses.json`.
- [ ] Fill in the authors and the repository URL in the README citation.

## Venue fit

Empirical security-of-ML evaluations with an open artifact usually fit:
- **IEEE SaTML** (Secure and Trustworthy ML): the best fit for the full study.
- **ACM AISec** (workshop at CCS): a good first venue for a shorter version.
- **NeurIPS Datasets & Benchmarks track**: if the framing leans on the cross-modality benchmark.

Check each venue's current call for papers for the deadline, page limit and artifact-evaluation
policy.

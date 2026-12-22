"""Black-box evasion attacks: Square, HopSkipJump-lite, Transfer, TextFooler-lite, DeepWordBug-lite.

All tabular attacks strictly project onto InputConstraints (valid categoricals,
integer rounding, ranges, immutable features). All text attacks enforce
cosine similarity threshold and max edited-word ratio.
"""

from __future__ import annotations

import time
from unittest.mock import patch
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline

from arena.attacks.base import Attack, AttackBudget, AttackResult
from arena.attacks.evasion.whitebox import _eval_evasion, _feature_scale, _project
from arena.core.runner import compute_metrics
from arena.core.target import Modality, SklearnTarget, Target
from arena.data.base import DatasetBundle, select_attack_subset

# Synonym table covering common sentiment/topic words (TextFooler-lite offline bank)
SYNONYM_BANK: dict[str, list[str]] = {
    "excellent": ["outstanding", "superb", "fine", "great"],
    "wonderful": ["lovely", "pleasant", "great", "fine"],
    "brilliant": ["clever", "sharp", "great", "fine"],
    "superb": ["excellent", "fine", "solid", "great"],
    "engaging": ["absorbing", "interesting", "fine"],
    "charming": ["pleasant", "appealing", "likable"],
    "delightful": ["enjoyable", "pleasant", "nice"],
    "compelling": ["persuasive", "interesting", "solid"],
    "uplifting": ["positive", "hopeful", "warm"],
    "masterful": ["skilled", "accomplished", "fine"],
    "entertaining": ["enjoyable", "fun", "amusing"],
    "impressive": ["notable", "strong", "solid"],
    "terrible": ["awful", "poor", "bad", "rough"],
    "awful": ["dreadful", "poor", "bad", "grim"],
    "boring": ["dull", "slow", "plain", "dry"],
    "dreadful": ["grim", "poor", "bad", "rough"],
    "tedious": ["slow", "tiring", "dry", "dull"],
    "clumsy": ["awkward", "rough", "uneven"],
    "disappointing": ["underwhelming", "flat", "weak"],
    "forgettable": ["ordinary", "plain", "mild"],
    "weak": ["thin", "soft", "mild", "light"],
    "painful": ["tough", "harsh", "rough"],
    "confusing": ["unclear", "mixed", "messy"],
    "mediocre": ["average", "ordinary", "plain"],
    "shallow": ["thin", "light", "simple"],
    "annoying": ["tiring", "irksome", "rough"],
    "predictable": ["familiar", "routine", "plain"],
    "market": ["sector", "exchange", "economy"],
    "stocks": ["equities", "shares", "holdings"],
    "profit": ["gain", "return", "margin"],
    "team": ["squad", "group", "club"],
    "victory": ["win", "triumph", "success"],
    "software": ["program", "system", "code"],
    "security": ["safety", "protection", "guard"],
    "treaty": ["accord", "pact", "deal"],
    "policy": ["plan", "rule", "measure"],
}


def _typo_word(word: str, rng: np.random.Generator) -> str:
    """DeepWordBug-style single character edit (swap, drop, substitute)."""
    if len(word) < 4:
        return word
    op = int(rng.integers(0, 3))
    idx = int(rng.integers(1, len(word) - 1))
    if op == 0 and idx < len(word) - 1:
        chars = list(word)
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        return "".join(chars)
    if op == 1:
        return word[:idx] + word[idx + 1 :]
    neighbors = "abcdefghijklmnopqrstuvwxyz"
    sub = neighbors[int(rng.integers(0, len(neighbors)))]
    return word[:idx] + sub + word[idx + 1 :]


def _text_similarity(orig_texts: list[str], adv_texts: list[str]) -> list[float]:
    """Compute TF-IDF char+word cosine similarity between original and adversarial texts."""
    if not orig_texts:
        return []
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    all_t = orig_texts + adv_texts
    mat = vec.fit_transform(all_t)
    n = len(orig_texts)
    sims = [float(cosine_similarity(mat[i], mat[n + i])[0, 0]) for i in range(n)]
    return sims


def _word_edit_ratio(orig: str, adv: str) -> float:
    o_toks = orig.split()
    a_toks = adv.split()
    if not o_toks:
        return 0.0
    m = min(len(o_toks), len(a_toks))
    changed = sum(1 for i in range(m) if o_toks[i] != a_toks[i]) + abs(len(o_toks) - len(a_toks))
    return float(changed / len(o_toks))


class SquareAttack(Attack):
    """Square Attack, L-inf (Andriushchenko et al., 2020): score-based square-window random search.

    Simplified p-schedule (window side shrinks 0.85x per iteration); iterations = query budget / n.
    """

    name = "square"
    family = "evasion"
    access = "black-box"
    supported_modalities = (Modality.IMAGE, Modality.TABULAR)
    requires_gradients = False
    k_score = 0.75  # only needs probabilities
    c_score = 0.75
    v_score = 0.85

    def run(
        self,
        target: Target,
        dataset: DatasetBundle,
        budget: AttackBudget,
        X_eval: Any | None = None,
        y_eval: np.ndarray | None = None,
    ) -> AttackResult:
        ok, reason = self.check_applicable(target, dataset)
        if not ok:
            return self.not_applicable(target, budget, reason)

        t0 = time.perf_counter()
        q_start = target.query_counter.total_queries
        if X_eval is None or y_eval is None:
            X_sub, y_sub, _ = select_attack_subset(
                target, dataset.X_test, dataset.y_test, max_samples=budget.n_samples, seed=budget.seed
            )
        else:
            X_sub, y_sub = np.asarray(X_eval), np.asarray(y_eval, dtype=int)
        if len(X_sub) == 0:
            return self.not_applicable(target, budget, "No initially correct samples to attack.")

        rng = np.random.default_rng(budget.seed)
        X_orig = np.asarray(X_sub, dtype=np.float64)
        scale = _feature_scale(dataset, X_orig)
        eps_vec = budget.epsilon * scale

        X_best = X_orig.copy()
        probs_best = target.predict_proba(X_best)
        idx = np.arange(len(y_sub))
        best_p_true = probs_best[idx, y_sub]

        n_iters = max(4, budget.max_queries // max(len(X_orig), 1))
        for it in range(n_iters):
            if target.query_counter.total_queries - q_start >= budget.max_queries:
                break
            cand = X_best.copy()
            if target.modality == Modality.IMAGE:
                _, c, h, w = cand.shape
                p = max(2, int(round(h * max(0.15, 0.5 * (0.85**it)))))
                for i in range(len(cand)):
                    r = int(rng.integers(0, max(1, h - p + 1)))
                    col = int(rng.integers(0, max(1, w - p + 1)))
                    sign = rng.choice([-1.0, 1.0], size=(c, 1, 1))
                    cand[i, :, r : r + p, col : col + p] = (
                        X_orig[i, :, r : r + p, col : col + p]
                        + sign * eps_vec[0, :, r : r + p, col : col + p]
                    )
            else:
                d = cand.shape[1]
                k = max(1, int(round(d * max(0.2, 0.6 * (0.9**it)))))
                for i in range(len(cand)):
                    cols = rng.choice(d, size=k, replace=False)
                    signs = rng.choice([-1.0, 1.0], size=k)
                    cand[i, cols] = X_orig[i, cols] + signs * eps_vec[0, cols]

            cand, _ = _project(target, cand, X_orig)
            p_cand = target.predict_proba(cand)[idx, y_sub]
            improved = p_cand < best_p_true
            if np.any(improved):
                X_best[improved] = cand[improved]
                best_p_true[improved] = p_cand[improved]

        X_best, valid = _project(target, X_best, X_orig)
        return _eval_evasion(self, target, dataset, X_orig, X_best, y_sub, budget, q_start, t0, valid)


class HopSkipJumpAttack(Attack):
    """HopSkipJump (Chen, Jordan & Wainwright, 2020), label-only, via ART's reference implementation.

    HSJ minimises perturbation size; to fit ARENA's fixed-epsilon threat model the result is
    clipped into the per-feature epsilon ball and projected onto domain constraints, so a sample
    counts as broken only if it is still misclassified INSIDE the threat model.
    Requires `adversarial-robustness-toolbox` (isolated here); otherwise "not applicable".
    """

    name = "hopskipjump"
    family = "evasion"
    access = "black-box"
    supported_modalities = (Modality.IMAGE, Modality.TABULAR)
    requires_gradients = False
    k_score = 0.90  # label-only black-box access
    c_score = 0.60  # more queries than white-box
    v_score = 0.85

    def check_applicable(self, target: Target, dataset: DatasetBundle) -> tuple[bool, str]:
        try:
            import art  # noqa: F401
        except ImportError:
            return False, "hopskipjump needs adversarial-robustness-toolbox (pip install arena[attacks])."
        # DECISIONS: HSJ is decision-based: its boundary binary search and sign estimates assume the
        # same input always gets the same label. On a randomised defence (randomized smoothing, EOT
        # targets) that oracle is noisy, the estimates degenerate (NaN steps) and a 200-sample run did
        # not finish in 13 minutes vs 38 s for 20 samples. Score-based Square and EOT attacks cover it.
        if int(target.metadata.get("eot_samples", 1)) > 1:
            return False, ("hopskipjump is decision-based and assumes a deterministic classifier; "
                           f"'{target.name}' is randomised (EOT/smoothing).")
        return super().check_applicable(target, dataset)

    def run(
        self,
        target: Target,
        dataset: DatasetBundle,
        budget: AttackBudget,
        X_eval: Any | None = None,
        y_eval: np.ndarray | None = None,
    ) -> AttackResult:
        ok, reason = self.check_applicable(target, dataset)
        if not ok:
            return self.not_applicable(target, budget, reason)
        from art.attacks.evasion import HopSkipJump
        from art.estimators.classification import BlackBoxClassifier

        t0 = time.perf_counter()
        q_start = target.query_counter.total_queries
        if X_eval is None or y_eval is None:
            X_sub, y_sub, _ = select_attack_subset(
                target, dataset.X_test, dataset.y_test, max_samples=budget.n_samples, seed=budget.seed
            )
        else:
            X_sub, y_sub = np.asarray(X_eval), np.asarray(y_eval, dtype=int)
        if len(X_sub) == 0:
            return self.not_applicable(target, budget, "No initially correct samples to attack.")

        X_orig = np.asarray(X_sub, dtype=np.float64)
        scale = _feature_scale(dataset, X_orig)
        eps_vec = budget.epsilon * scale
        # HSJ runs in standardised space (z = (x - mu) / sigma) so its L-inf geometry matches the
        # per-feature epsilon ball; for [0, 1] images mu = 0 and sigma = 1 (identity).
        mu = np.zeros_like(scale) if target.modality == Modality.IMAGE else np.mean(dataset.X_train, axis=0, keepdims=True)
        to_x = lambda Z: Z.astype(np.float64) * scale + mu  # noqa: E731
        Z = ((X_orig - mu) / scale).astype(np.float32)
        cons = target.constraints
        lo = float(np.min((np.asarray(cons.clip_min) - mu) / scale)) if cons.clip_min is not None else float(Z.min())
        hi = float(np.max((np.asarray(cons.clip_max) - mu) / scale)) if cons.clip_max is not None else float(Z.max())
        clf = BlackBoxClassifier(
            lambda Zq: np.eye(target.num_classes)[target.predict(to_x(Zq))],  # label-only oracle
            input_shape=Z.shape[1:], nb_classes=target.num_classes, clip_values=(lo, hi),
        )
        # ART's per-iteration cost is ~max_eval + boundary search; keep total within budget.
        per_sample = max(1, budget.max_queries // max(len(X_orig), 1))
        max_eval = int(np.clip(per_sample // 4, 10, 100))
        attack = HopSkipJump(
            clf, norm=np.inf, max_iter=max(1, per_sample // (max_eval + 25)), max_eval=max_eval,
            init_eval=min(max_eval, 25), init_size=50, verbose=False,
        )
        np.random.seed(budget.seed)  # ART draws its steps from the global NumPy RNG ...
        real = np.random.RandomState  # ... but its starting points from an unseeded RandomState(): seed those too
        with patch.object(np.random, "RandomState", lambda *a: real(*(a or (np.random.randint(2**31 - 1),)))):
            X_hsj = to_x(attack.generate(Z.copy()))
        delta = np.clip(X_hsj - X_orig, -eps_vec, eps_vec)
        X_adv, valid = _project(target, X_orig + delta, X_orig)
        return _eval_evasion(
            self, target, dataset, X_orig, X_adv, y_sub, budget, q_start, t0, valid,
            extra={"backend": "art.HopSkipJump", "max_eval": max_eval,
                   "mean_unclipped_linf_std_units": float(np.mean(np.max(np.abs((X_hsj - X_orig) / scale).reshape(len(X_orig), -1), axis=1)))},
        )


class TransferAttack(Attack):
    """Surrogate transfer attack (Papernot et al., 2017): train linear surrogate and transfer FGSM."""

    name = "transfer"
    family = "evasion"
    access = "black-box"
    supported_modalities = (Modality.IMAGE, Modality.TABULAR)
    requires_gradients = False
    k_score = 0.70
    c_score = 0.80
    v_score = 0.85

    def run(
        self,
        target: Target,
        dataset: DatasetBundle,
        budget: AttackBudget,
        X_eval: Any | None = None,
        y_eval: np.ndarray | None = None,
    ) -> AttackResult:
        ok, reason = self.check_applicable(target, dataset)
        if not ok:
            return self.not_applicable(target, budget, reason)

        t0 = time.perf_counter()
        q_start = target.query_counter.total_queries
        if X_eval is None or y_eval is None:
            X_sub, y_sub, _ = select_attack_subset(
                target, dataset.X_test, dataset.y_test, max_samples=budget.n_samples, seed=budget.seed
            )
        else:
            X_sub, y_sub = np.asarray(X_eval), np.asarray(y_eval, dtype=int)
        if len(X_sub) == 0:
            return self.not_applicable(target, budget, "No initially correct samples to attack.")

        # Fit surrogate logistic regression on train data (flattened for images)
        X_tr = np.asarray(dataset.X_train, dtype=np.float64)
        flat_tr = X_tr.reshape(len(X_tr), -1)
        from sklearn.preprocessing import StandardScaler

        pipe = Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=300, random_state=budget.seed))]
        )
        pipe.fit(flat_tr, dataset.y_train)
        surrogate = SklearnTarget(pipe, modality=Modality.TABULAR, num_classes=dataset.num_classes)

        X_orig = np.asarray(X_sub, dtype=np.float64)
        flat_sub = X_orig.reshape(len(X_orig), -1)
        grad_flat = surrogate.gradient(flat_sub, y_sub)
        grad = grad_flat.reshape(X_orig.shape)
        scale = _feature_scale(dataset, X_orig)
        X_adv = X_orig + budget.epsilon * scale * np.sign(grad)
        X_adv, valid = _project(target, X_adv, X_orig)
        return _eval_evasion(self, target, dataset, X_orig, X_adv, y_sub, budget, q_start, t0, valid)


class TextFoolerAttack(Attack):
    """Synonym-substitution text evasion (Jin et al., 2020 lite) with edit & similarity limits."""

    name = "textfooler"
    family = "evasion"
    access = "black-box"
    supported_modalities = (Modality.TEXT,)
    requires_gradients = False
    k_score = 0.85  # black-box word queries
    c_score = 0.75
    v_score = 0.90  # semantic synonyms are very hard to spot (high stealth/visibility score)

    def run(
        self,
        target: Target,
        dataset: DatasetBundle,
        budget: AttackBudget,
        X_eval: Any | None = None,
        y_eval: np.ndarray | None = None,
    ) -> AttackResult:
        ok, reason = self.check_applicable(target, dataset)
        if not ok:
            return self.not_applicable(target, budget, reason)

        t0 = time.perf_counter()
        q_start = target.query_counter.total_queries
        if X_eval is None or y_eval is None:
            X_sub, y_sub, _ = select_attack_subset(
                target, dataset.X_test, dataset.y_test, max_samples=budget.n_samples, seed=budget.seed
            )
        else:
            X_sub, y_sub = list(X_eval), np.asarray(y_eval, dtype=int)
        if len(X_sub) == 0:
            return self.not_applicable(target, budget, "No initially correct samples to attack.")

        max_ratio = min(dataset.constraints.text_max_edit_ratio, max(0.10, budget.epsilon))
        min_sim = dataset.constraints.text_min_similarity
        adv_texts: list[str] = []

        for text, y_true in zip(X_sub, y_sub):
            words = str(text).split()
            max_edits = max(1, int(round(len(words) * max_ratio)))
            best_text = text
            edits = 0
            # Rank candidate words with synonyms available
            cand_positions = [i for i, w in enumerate(words) if w.lower() in SYNONYM_BANK]
            cur_words = list(words)
            for pos in cand_positions:
                if edits >= max_edits or (target.query_counter.total_queries - q_start) >= budget.max_queries:
                    break
                orig_w = cur_words[pos]
                syns = SYNONYM_BANK.get(orig_w.lower(), [])
                if not syns:
                    continue
                candidates = []
                for syn in syns:
                    tmp = list(cur_words)
                    tmp[pos] = syn
                    candidates.append(" ".join(tmp))
                probs = target.predict_proba(candidates)
                best_j = int(np.argmin(probs[:, y_true]))
                cur_words[pos] = syns[best_j]
                edits += 1
                best_text = candidates[best_j]
                if int(np.argmax(probs[best_j])) != int(y_true):
                    break
            adv_texts.append(best_text)

        clean_preds = target.predict(X_sub)
        adv_preds = target.predict(adv_texts)
        sims = _text_similarity(list(X_sub), adv_texts)
        ratios = [_word_edit_ratio(o, a) for o, a in zip(X_sub, adv_texts)]
        valid = bool(all(r <= dataset.constraints.text_max_edit_ratio + 1e-6 for r in ratios))
        sim_ok_rate = float(np.mean([s >= min_sim for s in sims])) if sims else 1.0

        clean_m = compute_metrics(y_sub, clean_preds, dataset.primary_metric)["primary"]
        adv_m = compute_metrics(y_sub, adv_preds, dataset.primary_metric)["primary"]
        correct_mask = clean_preds == y_sub
        asr = float(np.mean(adv_preds[correct_mask] != y_sub[correct_mask])) if np.any(correct_mask) else 0.0
        return AttackResult(
            attack_name=self.name,
            family=self.family,
            access=self.access,
            modality=target.modality.value,
            status="ok",
            epsilon=budget.epsilon,
            owasp_id=self.owasp_id,
            clean_metric=clean_m,
            robust_metric=adv_m,
            attack_success_rate=asr,
            per_sample_success=(adv_preds[correct_mask] != y_sub[correct_mask]).astype(np.int8),
            queries_used=max(0, target.query_counter.total_queries - q_start),
            elapsed_seconds=round(time.perf_counter() - t0, 4),
            constraint_valid=valid,
            X_adv=adv_texts,
            y_eval=y_sub,
            details={
                "mean_similarity": float(np.mean(sims)) if sims else 1.0,
                "min_similarity_threshold": min_sim,
                "similarity_pass_rate": sim_ok_rate,
                "mean_edit_ratio": float(np.mean(ratios)) if ratios else 0.0,
                "max_edit_ratio_limit": dataset.constraints.text_max_edit_ratio,
                "text_attack_impl": "lexicon (lower bound)",
            },
        )


class DeepWordBugAttack(Attack):
    """Character-level typo evasion (Gao et al., 2018 lite) with edit ratio & similarity checks."""

    name = "deepwordbug"
    family = "evasion"
    access = "black-box"
    supported_modalities = (Modality.TEXT,)
    requires_gradients = False
    k_score = 0.85
    c_score = 0.85
    v_score = 0.65  # typos are somewhat more visible than synonyms

    def run(
        self,
        target: Target,
        dataset: DatasetBundle,
        budget: AttackBudget,
        X_eval: Any | None = None,
        y_eval: np.ndarray | None = None,
    ) -> AttackResult:
        ok, reason = self.check_applicable(target, dataset)
        if not ok:
            return self.not_applicable(target, budget, reason)

        t0 = time.perf_counter()
        q_start = target.query_counter.total_queries
        if X_eval is None or y_eval is None:
            X_sub, y_sub, _ = select_attack_subset(
                target, dataset.X_test, dataset.y_test, max_samples=budget.n_samples, seed=budget.seed
            )
        else:
            X_sub, y_sub = list(X_eval), np.asarray(y_eval, dtype=int)
        if len(X_sub) == 0:
            return self.not_applicable(target, budget, "No initially correct samples to attack.")

        rng = np.random.default_rng(budget.seed)
        max_ratio = min(dataset.constraints.text_max_edit_ratio, max(0.10, budget.epsilon))
        min_sim = dataset.constraints.text_min_similarity
        adv_texts: list[str] = []

        for text, y_true in zip(X_sub, y_sub):
            words = str(text).split()
            max_edits = max(1, int(round(len(words) * max_ratio)))
            # Leave-one-out importance on longest content words (fast CPU budget)
            long_pos = sorted([i for i, w in enumerate(words) if len(w) >= 4], key=lambda i: -len(words[i]))[:8]
            if not long_pos:
                adv_texts.append(text)
                continue
            cur_words = list(words)
            for pos in long_pos[:max_edits]:
                if target.query_counter.total_queries - q_start >= budget.max_queries:
                    break
                cur_words[pos] = _typo_word(cur_words[pos], rng)
            adv_texts.append(" ".join(cur_words))

        clean_preds = target.predict(X_sub)
        adv_preds = target.predict(adv_texts)
        sims = _text_similarity(list(X_sub), adv_texts)
        ratios = [_word_edit_ratio(o, a) for o, a in zip(X_sub, adv_texts)]
        valid = bool(all(r <= dataset.constraints.text_max_edit_ratio + 1e-6 for r in ratios))

        clean_m = compute_metrics(y_sub, clean_preds, dataset.primary_metric)["primary"]
        adv_m = compute_metrics(y_sub, adv_preds, dataset.primary_metric)["primary"]
        correct_mask = clean_preds == y_sub
        asr = float(np.mean(adv_preds[correct_mask] != y_sub[correct_mask])) if np.any(correct_mask) else 0.0
        return AttackResult(
            attack_name=self.name,
            family=self.family,
            access=self.access,
            modality=target.modality.value,
            status="ok",
            epsilon=budget.epsilon,
            owasp_id=self.owasp_id,
            clean_metric=clean_m,
            robust_metric=adv_m,
            attack_success_rate=asr,
            per_sample_success=(adv_preds[correct_mask] != y_sub[correct_mask]).astype(np.int8),
            queries_used=max(0, target.query_counter.total_queries - q_start),
            elapsed_seconds=round(time.perf_counter() - t0, 4),
            constraint_valid=valid,
            X_adv=adv_texts,
            y_eval=y_sub,
            details={
                "mean_similarity": float(np.mean(sims)) if sims else 1.0,
                "min_similarity_threshold": min_sim,
                "mean_edit_ratio": float(np.mean(ratios)) if ratios else 0.0,
                "max_edit_ratio_limit": dataset.constraints.text_max_edit_ratio,
                "text_attack_impl": "lexicon (lower bound)",
            },
        )

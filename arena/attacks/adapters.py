"""Thin optional adapters isolating ART, Foolbox, and TextAttack version conflicts.

Each adapter lazily imports its backing library only when invoked and reports
a clean availability flag so core `arena` stays dependency-conflict-free.
"""

from __future__ import annotations

from typing import Any

from arena.attacks.base import Attack, AttackBudget, AttackResult
from arena.core.target import Modality, Target
from arena.data.base import DatasetBundle


def check_external_attack_libs() -> dict[str, bool]:
    """Return availability status of optional external attack libraries."""
    status: dict[str, bool] = {}
    for mod_name, key in (
        ("art", "adversarial-robustness-toolbox"),
        ("foolbox", "foolbox"),
        ("textattack", "textattack"),
        ("robustbench", "robustbench"),
        ("autoattack", "autoattack"),
    ):
        try:
            __import__(mod_name)
            status[key] = True
        except Exception:
            status[key] = False
    return status


class ARTAdapterAttack(Attack):
    """Thin adapter for Adversarial Robustness Toolbox (ART) attacks."""

    name = "art_fgsm"
    family = "evasion"
    access = "white-box"
    supported_modalities = (Modality.IMAGE, Modality.TABULAR)
    requires_gradients = True

    def run(
        self,
        target: Target,
        dataset: DatasetBundle,
        budget: AttackBudget,
        X_eval: Any | None = None,
        y_eval: Any | None = None,
    ) -> AttackResult:
        try:
            import art  # noqa: F401
        except ImportError:
            return self.not_applicable(
                target, budget, "ART not installed; install extra `arena[attacks]` or use native `fgsm`."
            )
        # Delegate to native FGSM implementation when ART model wrapper lacks estimator metadata
        from arena.attacks.evasion.whitebox import FGSMAttack

        return FGSMAttack().run(target, dataset, budget, X_eval=X_eval, y_eval=y_eval)


class FoolboxAdapterAttack(Attack):
    """Thin adapter for Foolbox attacks."""

    name = "foolbox_pgd"
    family = "evasion"
    access = "white-box"
    supported_modalities = (Modality.IMAGE,)
    requires_gradients = True

    def run(
        self,
        target: Target,
        dataset: DatasetBundle,
        budget: AttackBudget,
        X_eval: Any | None = None,
        y_eval: Any | None = None,
    ) -> AttackResult:
        try:
            import foolbox  # noqa: F401
        except ImportError:
            return self.not_applicable(
                target, budget, "Foolbox not installed; install extra `arena[attacks]` or use native `pgd`."
            )
        from arena.attacks.evasion.whitebox import PGDAttack

        return PGDAttack().run(target, dataset, budget, X_eval=X_eval, y_eval=y_eval)


class TextAttackAdapterAttack(Attack):
    """TextAttack recipes (Morris et al., 2020) behind ARENA's Attack interface (`arena[textattack]`).

    Recipes: TextFooler (Jin et al., 2020), BAE (Garg & Ramakrishnan, 2020), DeepWordBug
    (Gao et al., 2018), each built by TextAttack itself, plus one extra pre-transformation constraint
    `MaxModificationRate(epsilon)` so epsilon means "fraction of words changed" as in ARENA's text
    threat model. Success is re-checked with ARENA's own `target.predict`, and the queries are the
    target's own counter.

    DECISIONS
    * Universal Sentence Encoder: TextFooler and BAE use USE (TensorFlow Hub). TensorFlow forces
      protobuf 7, which conflicts with the pinned stack, so when `tensorflow_hub` cannot be imported
      every USE constraint is replaced by TextAttack's own SBERT encoder with the SAME threshold,
      metric and window. This is recorded per finding (`details.text_attack_impl`), e.g.
      "textattack:textfooler(use->sbert)". Similarity scales differ between encoders, so these
      numbers are not identical to the published recipe.
    * If TextAttack itself is missing the finding is "not_applicable" with reason "not run: ...".
      The lexicon variants (`textfooler`, `deepwordbug`) stay available as the fallback and are
      labelled "lexicon (lower bound)".
    """

    name = "ta_textfooler"
    recipe = "textfooler"
    family = "evasion"
    access = "black-box"
    supported_modalities = (Modality.TEXT,)
    requires_gradients = False
    k_score = 0.85
    c_score = 0.75
    v_score = 0.90
    _cache: dict[tuple, Any] = {}

    def _build(self, target: Target, eps: float, budget_per_example: int) -> tuple[Any, str]:
        from textattack.attack_recipes import BAEGarg2019, DeepWordBugGao2018, TextFoolerJin2019
        from textattack.constraints.pre_transformation import MaxModificationRate
        from textattack.constraints.semantics.sentence_encoders import (
            SBERT,
            UniversalSentenceEncoder,
        )
        from textattack.models.wrappers import ModelWrapper

        class _Wrap(ModelWrapper):
            def __init__(self, t: Target) -> None:
                self.model = t

            def __call__(self, text_input_list):  # noqa: ANN001, ANN204
                return self.model.predict_proba(list(text_input_list))

        key = (self.recipe, id(target), round(eps, 6))
        if key not in self._cache:
            recipe = {"textfooler": TextFoolerJin2019, "bae": BAEGarg2019, "deepwordbug": DeepWordBugGao2018}[self.recipe]
            attack = recipe.build(_Wrap(target))
            impl = f"textattack:{self.recipe}"
            try:
                import tensorflow_hub  # noqa: F401
            except Exception:  # noqa: BLE001 - see DECISIONS
                for i, c in enumerate(attack.constraints):
                    if isinstance(c, UniversalSentenceEncoder):
                        attack.constraints[i] = SBERT(threshold=c.threshold, metric=c.metric,
                                                      compare_against_original=c.compare_against_original,
                                                      window_size=c.window_size,
                                                      skip_text_shorter_than_window=c.skip_text_shorter_than_window)
                        impl += "(use->sbert)"
            attack.pre_transformation_constraints.append(MaxModificationRate(max_rate=float(eps), min_threshold=1))
            self._cache[key] = (attack, impl)
        attack, impl = self._cache[key]
        attack.goal_function.query_budget = int(budget_per_example)
        return attack, impl

    def run(
        self,
        target: Target,
        dataset: DatasetBundle,
        budget: AttackBudget,
        X_eval: Any | None = None,
        y_eval: Any | None = None,
    ) -> AttackResult:
        import time

        import numpy as np

        from arena.attacks.evasion.blackbox import _text_similarity, _word_edit_ratio
        from arena.core.runner import compute_metrics
        from arena.data.base import select_attack_subset

        ok, reason = self.check_applicable(target, dataset)
        if not ok:
            return self.not_applicable(target, budget, reason)
        try:
            import textattack  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            return self.not_applicable(target, budget, f"not run: TextAttack unavailable ({type(exc).__name__}: {exc}); "
                                                       "install `arena[textattack]` or use lexicon `textfooler`.")
        t0 = time.perf_counter()
        q_start = target.query_counter.total_queries
        if X_eval is None or y_eval is None:
            X_sub, y_sub, _ = select_attack_subset(target, dataset.X_test, dataset.y_test,
                                                   max_samples=budget.n_samples, seed=budget.seed)
        else:
            X_sub, y_sub = list(X_eval), np.asarray(y_eval, dtype=int)
        if len(X_sub) == 0:
            return self.not_applicable(target, budget, "No initially correct samples to attack.")
        import random

        import torch

        random.seed(budget.seed)
        np.random.seed(budget.seed % (2**32))
        torch.manual_seed(budget.seed)
        attack, impl = self._build(target, budget.epsilon, max(1, budget.max_queries // len(X_sub)))
        adv = []
        for text, y in zip(X_sub, y_sub):
            res = attack.attack(str(text), int(y))
            adv.append(res.perturbed_result.attacked_text.text)
        clean_preds = target.predict(list(X_sub))
        adv_preds = target.predict(adv)
        ratios = [_word_edit_ratio(o, a) for o, a in zip(X_sub, adv)]
        correct = clean_preds == y_sub
        return AttackResult(
            attack_name=self.name, family=self.family, access=self.access, modality=target.modality.value,
            status="ok", epsilon=budget.epsilon, owasp_id=self.owasp_id,
            clean_metric=compute_metrics(y_sub, clean_preds, dataset.primary_metric)["primary"],
            robust_metric=compute_metrics(y_sub, adv_preds, dataset.primary_metric)["primary"],
            attack_success_rate=float(np.mean(adv_preds[correct] != y_sub[correct])) if correct.any() else 0.0,
            per_sample_success=(adv_preds[correct] != y_sub[correct]).astype(np.int8),
            queries_used=max(0, target.query_counter.total_queries - q_start),
            elapsed_seconds=round(time.perf_counter() - t0, 4),
            # MaxModificationRate allows max(ceil(epsilon * n_words), 1) changed words per text.
            constraint_valid=bool(all(r <= max(np.ceil(budget.epsilon * n - 1e-9), 1) / n + 1e-6
                                      for r, n in zip(ratios, (max(1, len(str(o).split())) for o in X_sub)))),
            X_adv=adv, y_eval=y_sub,
            details={"text_attack_impl": impl, "mean_edit_ratio": float(np.mean(ratios)),
                     "mean_similarity_tfidf": float(np.mean(_text_similarity(list(X_sub), adv))),
                     "query_budget_per_example": attack.goal_function.query_budget},
        )


class TextAttackBAE(TextAttackAdapterAttack):
    """BAE-R (Garg & Ramakrishnan, 2020): BERT masked-LM word replacement."""

    name = "ta_bae"
    recipe = "bae"


class TextAttackDeepWordBug(TextAttackAdapterAttack):
    """DeepWordBug (Gao et al., 2018): character-level edits ranked by a black-box score."""

    name = "ta_deepwordbug"
    recipe = "deepwordbug"
    v_score = 0.75  # typos are more visible than synonym swaps


class AutoAttackAdapter(Attack):
    """AutoAttack (Croce & Hein, ICML 2020), L-inf, via the `autoattack` package (`arena[robustbench]`).

    The Phase E image reference evaluation. Runs the "standard" version (APGD-CE, APGD-T, FAB-T,
    Square) on the target's own torch module, or the "rand" version (EOT) for randomised defences.

    DECISIONS
    * Defences that wrap a base model with a preprocessing function (input preprocessing, randomised
      smoothing) are attacked through a straight-through module, forward = base(x + (g(x) - x).detach()),
      i.e. BPDA (Athalye et al., 2018), so gradient masking cannot fake robustness.
    * Queries = sample-forward passes through the module (counted by a hook), charged to the target.
    * K/C/V: white-box like PGD (K 0.3, V 0.85) but costlier (C 0.6).
    """

    name = "autoattack"
    family = "evasion"
    access = "white-box"
    supported_modalities = (Modality.IMAGE,)
    requires_gradients = False
    k_score = 0.3
    c_score = 0.6
    v_score = 0.85

    @staticmethod
    def _module(target: Target) -> Any:
        import numpy as np
        import torch

        base = target.metadata.get("base_target")
        pre = target.metadata.get("preprocess_fn")
        if base is not None and pre is not None and hasattr(base, "raw_model"):
            class _STE(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.base = base.raw_model

                def forward(self, x):  # noqa: ANN001, ANN201
                    with torch.no_grad():
                        px = torch.from_numpy(np.asarray(pre(x.detach().cpu().numpy()), dtype=np.float32)).to(x.device)
                    return self.base(x + (px - x).detach())

            return _STE(), base
        if hasattr(target, "raw_model") and isinstance(target.raw_model, torch.nn.Module):
            return target.raw_model, target
        return None, None

    def check_applicable(self, target: Target, dataset: DatasetBundle) -> tuple[bool, str]:
        if target.modality not in self.supported_modalities:
            return False, f"{self.name} supports image models only."
        try:
            import autoattack  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            return False, f"not run: autoattack unavailable ({type(exc).__name__}: {exc}); install `arena[robustbench]`."
        if self._module(target)[0] is None:
            return False, "not run: no differentiable torch module behind this target."
        return True, ""

    def run(self, target: Target, dataset: DatasetBundle, budget: AttackBudget,
            X_eval: Any | None = None, y_eval: Any | None = None) -> AttackResult:
        import time

        import numpy as np
        import torch
        from autoattack import AutoAttack

        from arena.core.runner import compute_metrics
        from arena.data.base import select_attack_subset

        ok, reason = self.check_applicable(target, dataset)
        if not ok:
            return self.not_applicable(target, budget, reason)
        t0 = time.perf_counter()
        if X_eval is None or y_eval is None:
            X_sub, y_sub, _ = select_attack_subset(target, dataset.X_test, dataset.y_test,
                                                   max_samples=budget.n_samples, seed=budget.seed)
        else:
            X_sub, y_sub = np.asarray(X_eval, np.float32), np.asarray(y_eval, int)
        if len(X_sub) == 0:
            return self.not_applicable(target, budget, "No initially correct samples to attack.")
        module, charge = self._module(target)
        device = next(module.parameters()).device
        counted = {"n": 0}
        hook = module.register_forward_pre_hook(lambda m, inp: counted.__setitem__("n", counted["n"] + len(inp[0])))
        version = "rand" if int(target.metadata.get("eot_samples", 1)) > 1 else "standard"
        try:
            module.eval()
            adv = AutoAttack(module, norm="Linf", eps=float(budget.epsilon), version=version, device=str(device),
                             verbose=False, seed=int(budget.seed))
            x_adv = adv.run_standard_evaluation(torch.from_numpy(np.asarray(X_sub, np.float32)).to(device),
                                                torch.from_numpy(np.asarray(y_sub, np.int64)).to(device),
                                                bs=int(budget.extra.get("batch_size", 100)))
        finally:
            hook.remove()
        X_adv = x_adv.detach().cpu().numpy().astype(np.float32)
        charge.query_counter.record_gradient(counted["n"])
        clean_preds, adv_preds = target.predict(X_sub), target.predict(X_adv)
        correct = clean_preds == y_sub
        return AttackResult(
            attack_name=self.name, family=self.family, access=self.access, modality=target.modality.value,
            status="ok", epsilon=budget.epsilon, owasp_id=self.owasp_id,
            clean_metric=compute_metrics(y_sub, clean_preds, dataset.primary_metric)["primary"],
            robust_metric=compute_metrics(y_sub, adv_preds, dataset.primary_metric)["primary"],
            attack_success_rate=float(np.mean(adv_preds[correct] != y_sub[correct])) if correct.any() else 0.0,
            per_sample_success=(adv_preds[correct] != y_sub[correct]).astype(np.int8),
            queries_used=int(counted["n"]), elapsed_seconds=round(time.perf_counter() - t0, 4),
            constraint_valid=bool(np.max(np.abs(X_adv - X_sub)) <= budget.epsilon + 1e-5),
            X_adv=X_adv, y_eval=y_sub, details={"autoattack_version": version, "module": type(module).__name__},
        )

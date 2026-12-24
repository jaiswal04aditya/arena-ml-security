"""Runs the OFFICIAL Constrained Adaptive Attack (CAA) in its own environment; called by arena.constraint_study.

CAA: T. Simonetto, S. Ghamizi, M. Cordy, NeurIPS 2024. Code: serval-uni-lu/tabularbench (MIT), used unmodified.
Its pins (numpy < 1.24, pandas < 2, pymoo 0.5) conflict with ARENA's, so it lives in .venv-caa. Setup, once:

  python -m venv .venv-caa
  .venv-caa\\Scripts\\python -m pip install "numpy<1.24" "pandas<2" "scipy<1.12" "scikit-learn<1.4" torch==2.5.1 tqdm joblib requests einops pymoo==0.5.0
  .venv-caa\\Scripts\\python -m pip install --no-deps torchattacks==3.4.0
  git clone https://github.com/serval-uni-lu/tabularbench.git .venv-caa/tabularbench
  git -C .venv-caa/tabularbench checkout bfb75415a6a31a41ddfeef34478eea1da227d19c

Does not import arena. Usage: python scripts/_caa_runner.py <workdir with model.pt, in.npz, runs.json>

DECISIONS
* CAA expects features scaled to [0, 1] with one epsilon. `SigmaScaler` maps x to ((x - mu) / sigma - zmin) / R
  with a single range R for all features, so epsilon * sigma per feature becomes epsilon / R everywhere.
* CAPGD keeps features in range only by clamping scaled values to [0, 1], which assumes one min-max scale per
  feature. With a single R that clamp no longer matches each feature's range, so the scaler clamps to it instead.
* n_gen is the largest value that keeps CAA inside the query cap, counting its own success checks.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from tabularbench.attacks.caa.caa import ConstrainedAutoAttack
from tabularbench.attacks.capgd.capgd import CAPGD
from tabularbench.constraints.constraints import Constraints

POP, OFFSPRING, STEPS = 203, 100, 10  # the authors' defaults


class SigmaScaler:
    def __init__(self, mu: np.ndarray, scale: np.ndarray, zmin: float, rng: float, lo: np.ndarray, hi: np.ndarray) -> None:
        self.lo, self.hi = lo.reshape(1, -1), hi.reshape(1, -1)
        self.a, self.b = (scale * rng).reshape(1, -1), (mu + zmin * scale).reshape(1, -1)

    def _c(self, x, v):  # noqa: ANN001, ANN202
        return torch.as_tensor(v, dtype=x.dtype, device=x.device) if isinstance(x, torch.Tensor) else v

    def transform(self, x):  # noqa: ANN001, ANN202
        return (x - self._c(x, self.b)) / self._c(x, self.a)

    def inverse_transform(self, z):  # noqa: ANN001, ANN202
        x = z * self._c(z, self.a) + self._c(z, self.b)
        if isinstance(x, torch.Tensor):  # value clamped, gradient passed through, as when CAPGD clamps to [0, 1]
            return x + (torch.minimum(torch.maximum(x, self._c(x, self.lo)), self._c(x, self.hi)) - x).detach()
        return np.clip(x, self.lo, self.hi)

    def transform_mask(self, m):  # noqa: ANN001, ANN202
        return m


class Net(torch.nn.Module):
    """TorchScript model with a query counter; casts to float32, because MOEVA works in float64."""

    def __init__(self, f: torch.nn.Module) -> None:
        super().__init__()
        self.f, self.queries = f, 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.queries += len(x)
        return self.f(x.float())


class Classifier:
    def __init__(self, net: Net) -> None:
        self.wrapper_model = net

    def predict_proba(self, x) -> np.ndarray:  # noqa: ANN001
        with torch.no_grad():
            return torch.softmax(self.wrapper_model(torch.as_tensor(np.asarray(x))), dim=1).numpy()


def main() -> None:
    work = Path(sys.argv[1])
    d, cfg = np.load(work / "in.npz"), json.loads((work / "runs.json").read_text(encoding="utf-8"))
    X, y, mu, scale = d["X"], d["y"], d["mu"].ravel(), d["scale"].ravel()
    lo, hi = d["lo"], d["hi"]
    zmin = float(min(((lo - mu) / scale).min(), ((X - mu) / scale).min()))
    zmax = float(max(((hi - mu) / scale).max(), ((X - mu) / scale).max()))
    scaler = SigmaScaler(mu, scale, zmin, zmax - zmin, lo, hi)
    cons = Constraints(feature_types=d["kind"].astype(object), mutable_features=d["mutable"], lower_bounds=lo, upper_bounds=hi,
                       relation_constraints=None, feature_names=np.array([f"f{i}" for i in range(X.shape[1])]))
    net = Net(torch.jit.load(str(work / "model.pt")).eval())
    clf = Classifier(net)
    advs, info = {}, []
    for i, r in enumerate(cfg["runs"]):
        eps, cap, seed = r["epsilon"] / (zmax - zmin), r["cap"], cfg["seed"]
        # two CAPGD restarts (STEPS + 1 gradients each), 1 label check, 3 success checks; the final population is evaluated twice
        fixed = 2 * (STEPS + 1) + 1 + 4
        n_gen = 100 if cap == 0 else 1 + (cap - fixed - 2 * POP) // OFFSPRING
        kw = dict(norm="Linf", eps=eps, seed=seed, steps=STEPS)
        if n_gen >= 1:
            atk = ConstrainedAutoAttack(cons, cons, scaler, net, clf.predict_proba, n_jobs=1, n_gen=n_gen, n_offsprings=OFFSPRING, **kw)
            stages = "capgd+moeva"
        else:
            atk = CAPGD(cons, scaler, net, clf.predict_proba, n_restarts=2, best_restart=False, eps_margin=0.01, **kw)
            stages = "capgd"
        net.queries, t0 = 0, time.perf_counter()
        with joblib.parallel_config(backend="threading"):
            adv = atk(torch.tensor(X, dtype=torch.float32), torch.tensor(y).long())
        # add the change to the original row: untouched features keep their exact (float64) value
        advs[f"adv{i}"] = X + (np.asarray(adv.detach().numpy(), dtype=np.float64) - X.astype(np.float32))
        info.append({"stages": stages, "n_gen": max(n_gen, 0), "queries_per_row": round(net.queries / len(X), 2),
                     "seconds": round(time.perf_counter() - t0, 1)})
        print(r, info[-1], flush=True)
    np.savez(work / "out.npz", **advs)
    (work / "out.json").write_text(json.dumps(info), encoding="utf-8")


if __name__ == "__main__":
    main()

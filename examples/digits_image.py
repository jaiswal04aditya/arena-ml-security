"""Sample project 4: test your own PyTorch image model and find a defence for it.

Uses the small handwritten-digit images that come with scikit-learn, so nothing is downloaded.
Images must have shape (n, channels, height, width) with values from 0 to 1.

    python examples/digits_image.py
"""

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

from arena.core.runner import evaluate_target
from arena.core.target import InputConstraints, Modality, PyTorchTarget
from arena.data import DatasetBundle
from arena.report import generate_full_report
from arena.scanner import evaluate_attack_portfolio
from arena.search import EvolutionaryDefenceSearch, run_selfplay_arena

OUT = "outputs/examples/digits"
EPS = 0.1


def train(X: np.ndarray, y: np.ndarray) -> nn.Module:
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                        nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32 * 16, 10))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    xb, yb = torch.tensor(X), torch.tensor(y, dtype=torch.long)
    for _ in range(15):
        for idx in torch.randperm(len(xb)).split(64):
            opt.zero_grad()
            nn.functional.cross_entropy(net(xb[idx]), yb[idx]).backward()
            opt.step()
    return net.eval()


def main() -> None:
    images, labels = load_digits(return_X_y=True)
    images = (images / 16.0).reshape(-1, 1, 8, 8).astype(np.float32)
    X_tr, X_te, y_tr, y_te = train_test_split(images, labels, test_size=0.3, random_state=0, stratify=labels)
    limits = InputConstraints(clip_min=0.0, clip_max=1.0)
    data = DatasetBundle(name="digits", modality=Modality.IMAGE, X_train=X_tr, y_train=y_tr, X_test=X_te, y_test=y_te,
                         num_classes=10, constraints=limits, class_names=[str(i) for i in range(10)])

    target = PyTorchTarget(train(X_tr, y_tr), modality=Modality.IMAGE, num_classes=10, constraints=limits, name="digits_cnn")
    target.metadata["frozen"] = True  # ARENA does not know how to retrain it, so it tries wrapper defences only
    clean = evaluate_target(target, X_te, y_te, data.primary_metric)["primary"]
    findings = evaluate_attack_portfolio(target, data, epsilons=[EPS], max_queries=6000, seed=0)
    for f in findings:
        print(f"{f['attack_name']:20} {f['status']:15} severity {f['severity_score']:.2f} ({f['severity_band']})")
    defences = EvolutionaryDefenceSearch(population_size=4, generations=2, seed=0, epsilon=EPS, square_queries=6000).run(target, data)
    rounds = run_selfplay_arena(target, data, epsilon=EPS, seed=0)
    report = generate_full_report(out_dir=OUT, model_name=target.name, dataset_name=data.name, modality="image",
                                  primary_metric=data.primary_metric, clean_metric=clean, config_hash="example", findings=findings,
                                  defence_rows=defences["candidates"], selfplay_rows=rounds["records"])
    best = defences["recommended"]
    print(f"Clean {data.primary_metric} {clean:.3f}, max severity {report['max_severity']:.2f}")
    print(f"Best defence tried: {best['defence_combo']} (accuracy under attack {best['robust_accuracy']:.2f})")
    print(f"Report: {report['html']}")


if __name__ == "__main__":
    main()

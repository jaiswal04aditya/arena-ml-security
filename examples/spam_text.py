"""Sample project 3: test your own text classifier (a spam filter) from Python.

`arena scan` reads tables only, so text models use the Python API. The messages are
random word lists, so the example needs no download.

    python examples/spam_text.py
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from arena.core.runner import evaluate_target
from arena.core.target import InputConstraints, Modality, SklearnTarget
from arena.data import DatasetBundle
from arena.report import generate_full_report
from arena.scanner import evaluate_attack_portfolio

OUT = "outputs/examples/spam"
SPAM = ["win", "free", "prize", "cash", "urgent", "offer", "claim", "winner"]
HAM = ["meeting", "lunch", "report", "home", "film", "project", "family", "train"]
EITHER = ["great", "good", "today", "call", "please", "send", "new", "best", "time", "really", "message", "thanks", "tomorrow", "see"]


def make_messages(n: int = 1200, seed: int = 0) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    texts = []
    for s in y:
        telling = [rng.choice(SPAM if (rng.random() < 0.85) == bool(s) else HAM) for _ in range(rng.integers(1, 4))]
        texts.append(" ".join(rng.permutation([*telling, *rng.choice(EITHER, 7)])))
    return texts, np.where(rng.random(n) < 0.05, 1 - y, y)  # 5% label mistakes, as in real data


def main() -> None:
    texts, y = make_messages()
    data = DatasetBundle(name="my_messages", modality=Modality.TEXT, X_train=texts[:900], y_train=y[:900], X_test=texts[900:],
                         y_test=y[900:], num_classes=2, constraints=InputConstraints(), class_names=["ham", "spam"])
    model = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(data.X_train, data.y_train)

    target = SklearnTarget(model, modality=Modality.TEXT, num_classes=2, name="spam_filter")
    target.metadata["frozen"] = True  # test the model as it is; ARENA must not retrain it
    clean = evaluate_target(target, data.X_test, data.y_test, data.primary_metric)["primary"]
    findings = evaluate_attack_portfolio(target, data, max_queries=6000, seed=0)
    for f in findings:
        print(f"{f['attack_name']:20} {f['status']:15} severity {f['severity_score']:.2f} ({f['severity_band']})")
    report = generate_full_report(out_dir=OUT, model_name=target.name, dataset_name=data.name, modality="text",
                                  primary_metric=data.primary_metric, clean_metric=clean, config_hash="example", findings=findings)
    print(f"Clean {data.primary_metric} {clean:.3f}, max severity {report['max_severity']:.2f}. Report: {report['html']}")


if __name__ == "__main__":
    main()

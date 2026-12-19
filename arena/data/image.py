"""Image dataset loaders (Fashion-MNIST, CIFAR-10 + CIFAR-10.1, GTSRB).

Real torchvision data by default. With `source=synthetic` (tests/CI only) generates
deterministic structured images (distinct geometric patterns, textures, and color profiles per class)
matching the target shape/channels/classes so CNN/ResNet-18/ViT training,
evasion, corruption, shift, and poisoning work identically on laptop CPUs.
"""

from __future__ import annotations

import numpy as np

from arena.core.config import DataConfig
from arena.core.target import InputConstraints, Modality
from arena.data.base import DatasetBundle


def _make_structured_images(
    n_samples: int,
    channels: int,
    size: int,
    num_classes: int,
    seed: int,
    shift_brightness: float = 0.0,
    shift_noise: float = 0.06,
) -> tuple[np.ndarray, np.ndarray]:
    """Create class-distinct synthetic images in [0, 1] NCHW float32."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, channels, size, size), dtype=np.float32)
    y = rng.integers(0, num_classes, size=n_samples)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / max(size - 1, 1)
    for i, cls in enumerate(y):
        img = rng.normal(0.18, 0.05, size=(channels, size, size)).astype(np.float32)
        angle = (cls * np.pi / max(num_classes, 1)) + rng.uniform(-0.12, 0.12)
        cx = 0.5 + 0.16 * np.cos(2 * np.pi * cls / num_classes) + rng.uniform(-0.05, 0.05)
        cy = 0.5 + 0.16 * np.sin(2 * np.pi * cls / num_classes) + rng.uniform(-0.05, 0.05)
        rad = ((xx - cx) ** 2 + (yy - cy) ** 2) ** 0.5

        pattern_type = cls % 4
        if pattern_type == 0:
            # Disc / ring
            mask = (rad < 0.22).astype(np.float32)
        elif pattern_type == 1:
            # Diagonal stripe band
            proj = xx * np.cos(angle) + yy * np.sin(angle)
            mask = (np.sin(proj * 12.0 + cls) > 0.25).astype(np.float32) * 0.85
        elif pattern_type == 2:
            # Cross / rectangle block
            mask = ((np.abs(xx - cx) < 0.16) & (np.abs(yy - cy) < 0.28)).astype(np.float32)
        else:
            # Corner quadrant gradient
            mask = ((xx - 0.5) * np.cos(angle) + (yy - 0.5) * np.sin(angle) > 0.0).astype(np.float32) * 0.8

        for c in range(channels):
            gain = 0.55 + 0.25 * np.sin(cls * 1.7 + c * 2.1)
            img[c] += mask * gain + shift_brightness
        img += rng.normal(0.0, shift_noise, size=img.shape).astype(np.float32)
        X[i] = np.clip(img, 0.0, 1.0)
    return X, y


_CIFAR101_URL = "https://github.com/modestyachts/CIFAR-10.1/raw/master/datasets/cifar10.1_v6_{}.npy"


def _load_real_images(name: str, cache_dir: str) -> tuple:
    """Return full real (X_train, y_train, X_test, y_test, X_shift, y_shift, shift_name, classes).

    DECISIONS: CIFAR-10's shift set is the real CIFAR-10.1 v6 test set (Recht et al., 2019).
    Fashion-MNIST has no natural shifted test set, so its shift threat is "not applicable"
    (corruptions are still covered by the corruption family). GTSRB is resized to 32x32.
    """
    from pathlib import Path

    from torchvision import datasets, transforms

    if name == "fashion_mnist":
        tr = datasets.FashionMNIST(cache_dir, train=True, download=True)
        te = datasets.FashionMNIST(cache_dir, train=False, download=True)
        f = lambda d: d.data.numpy()[:, None].astype(np.float32) / 255.0  # noqa: E731
        return f(tr), tr.targets.numpy(), f(te), te.targets.numpy(), None, None, None, list(tr.classes)
    if name == "cifar10":
        f = lambda a: a.transpose(0, 3, 1, 2).astype(np.float32) / 255.0  # noqa: E731
        try:
            tr = datasets.CIFAR10(cache_dir, train=True, download=True)
            te = datasets.CIFAR10(cache_dir, train=False, download=True)
            Xtr, ytr, Xte, yte = tr.data, np.asarray(tr.targets), te.data, np.asarray(te.targets)
        except Exception:  # same data from the Hugging Face mirror when the Toronto host is down
            from datasets import load_dataset as hf_load

            hf = hf_load("uoft-cs/cifar10", cache_dir=f"{cache_dir}/hf")
            arr = lambda sp: np.stack([np.asarray(im) for im in hf[sp]["img"]])  # noqa: E731
            Xtr, ytr, Xte, yte = arr("train"), np.asarray(hf["train"]["label"]), arr("test"), np.asarray(hf["test"]["label"])
        d = Path(cache_dir) / "cifar10_1"
        d.mkdir(parents=True, exist_ok=True)
        for part in ("data", "labels"):
            fp = d / f"cifar10.1_v6_{part}.npy"
            if not fp.exists():
                import ssl
                import urllib.request

                import certifi

                ctx = ssl.create_default_context(cafile=certifi.where())
                with urllib.request.urlopen(_CIFAR101_URL.format(part), context=ctx, timeout=120) as r:
                    fp.write_bytes(r.read())
        X_s = f(np.load(d / "cifar10.1_v6_data.npy"))
        y_s = np.load(d / "cifar10.1_v6_labels.npy").astype(int)
        classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
        return f(Xtr), ytr, f(Xte), yte, X_s, y_s, "cifar10.1_v6", classes
    if name == "gtsrb":
        tf = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
        tr = datasets.GTSRB(cache_dir, split="train", download=True, transform=tf)
        te = datasets.GTSRB(cache_dir, split="test", download=True, transform=tf)
        stack = lambda ds: (np.stack([x.numpy() for x, _ in ds]), np.array([t for _, t in ds]))  # noqa: E731
        (Xtr, ytr), (Xte, yte) = stack(tr), stack(te)
        return Xtr, ytr, Xte, yte, None, None, None, [f"sign_{i}" for i in range(43)]
    raise ValueError(f"Unsupported image dataset: {name}")


def _subsample(X: np.ndarray, y: np.ndarray, n: int | None, rng: np.random.Generator) -> tuple:
    if n is None or n >= len(y):
        return X, y
    idx = np.sort(rng.choice(len(y), size=n, replace=False))
    return X[idx], y[idx]


def load_image_dataset(config: DataConfig, seed: int = 42) -> DatasetBundle:
    """Load Fashion-MNIST, CIFAR-10 (+CIFAR-10.1 shift) or GTSRB as [0, 1] NCHW float32.

    Real data by default (raises if unavailable); `source=synthetic` opts into generated images.
    """
    name = config.name.lower()
    if config.source == "real":
        try:
            X_train, y_train, X_test, y_test, X_shift, y_shift, shift_name, class_names = (
                _load_real_images(name, config.cache_dir)
            )
        except ValueError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Real dataset '{name}' unavailable ({exc!r}); set data.source=synthetic for smoke tests."
            ) from exc
        rng = np.random.default_rng(config.split_seed)
        X_train, y_train = _subsample(X_train, y_train, config.max_train_samples, rng)
        X_test, y_test = _subsample(X_test, y_test, config.max_test_samples, rng)
        if X_shift is not None:
            X_shift, y_shift = _subsample(X_shift, y_shift, config.max_test_samples, rng)
        num_classes = len(class_names)
        source = f"torchvision-{name}"
    else:
        n_train = int(config.max_train_samples or 400)
        n_test = int(config.max_test_samples or 150)
        source = "synthetic"
        if name == "fashion_mnist":
            channels, size, num_classes = 1, 28, 10
            class_names = [
                "tshirt", "trouser", "pullover", "dress", "coat",
                "sandal", "shirt", "sneaker", "bag", "ankle_boot",
            ]
            shift_name = "fashion_mnist_shift"
        elif name == "cifar10":
            channels, size, num_classes = 3, 32, 10
            class_names = [
                "airplane", "auto", "bird", "cat", "deer",
                "dog", "frog", "horse", "ship", "truck",
            ]
            shift_name = "cifar10_1_shift"
        elif name == "gtsrb":
            channels, size, num_classes = 3, 32, 8
            class_names = [f"sign_{i}" for i in range(num_classes)]
            shift_name = "gtsrb_weather_shift"
        else:
            raise ValueError(f"Unsupported image dataset: {config.name}")

        X_train, y_train = _make_structured_images(
            n_train, channels, size, num_classes, seed=seed, shift_brightness=0.0, shift_noise=0.08
        )
        X_test, y_test = _make_structured_images(
            n_test, channels, size, num_classes, seed=seed + 100, shift_brightness=0.0, shift_noise=0.08
        )
        X_shift, y_shift = _make_structured_images(
            n_test, channels, size, num_classes, seed=seed + 200, shift_brightness=0.14, shift_noise=0.15
        )

    constraints = InputConstraints(clip_min=0.0, clip_max=1.0)
    return DatasetBundle(
        name=name,
        modality=Modality.IMAGE,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        num_classes=num_classes,
        constraints=constraints,
        X_shift=X_shift,
        y_shift=y_shift,
        shift_name=shift_name,
        class_names=class_names,
        is_imbalanced=False,
        primary_metric="accuracy",
        metadata={
            "source": source,
            "seed": seed,
            "split_seed": config.split_seed,
            "shape": list(X_train.shape[1:]),
        },
    )

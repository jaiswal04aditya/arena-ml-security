"""Image dataset loaders (Fashion-MNIST, CIFAR-10, GTSRB) with offline fallbacks.

When `allow_download=False` or offline, generates deterministic structured
images (distinct geometric patterns, textures, and color profiles per class)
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


def _try_torchvision(
    name: str, cache_dir: str, n_train: int, n_test: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, list[str]] | None:
    try:
        from torchvision import datasets, transforms
    except ImportError:
        return None
    try:
        tf = transforms.ToTensor()
        if name == "fashion_mnist":
            tr = datasets.FashionMNIST(root=cache_dir, train=True, download=True, transform=tf)
            te = datasets.FashionMNIST(root=cache_dir, train=False, download=True, transform=tf)
            cls_names = list(tr.classes)
            n_cls = 10
        elif name == "cifar10":
            tr = datasets.CIFAR10(root=cache_dir, train=True, download=True, transform=tf)
            te = datasets.CIFAR10(root=cache_dir, train=False, download=True, transform=tf)
            cls_names = list(tr.classes)
            n_cls = 10
        else:
            return None

        rng = np.random.default_rng(seed)
        tr_idx = rng.choice(len(tr), size=min(n_train, len(tr)), replace=False)
        te_idx = rng.choice(len(te), size=min(n_test, len(te)), replace=False)
        X_train = np.stack([tr[int(i)][0].numpy() for i in tr_idx], axis=0).astype(np.float32)
        y_train = np.array([int(tr[int(i)][1]) for i in tr_idx], dtype=int)
        X_test = np.stack([te[int(i)][0].numpy() for i in te_idx], axis=0).astype(np.float32)
        y_test = np.array([int(te[int(i)][1]) for i in te_idx], dtype=int)
        return X_train, y_train, X_test, y_test, n_cls, cls_names
    except Exception:
        return None


def load_image_dataset(config: DataConfig, seed: int = 42) -> DatasetBundle:
    """Load Fashion-MNIST, CIFAR-10, or GTSRB with shift split and [0, 1] constraints."""
    name = config.name.lower()
    n_train = int(config.max_train_samples or 400)
    n_test = int(config.max_test_samples or 150)

    source = "synthetic-offline"
    loaded = None
    if config.allow_download and name in ("fashion_mnist", "cifar10"):
        loaded = _try_torchvision(name, config.cache_dir, n_train, n_test, seed)

    if loaded is not None:
        X_train, y_train, X_test, y_test, num_classes, class_names = loaded
        source = f"torchvision-{name}"
        shift_name = f"{name}_shift"
        rng = np.random.default_rng(seed + 777)
        X_shift = np.clip(X_test * 0.92 + 0.06 + rng.normal(0.0, 0.04, X_test.shape), 0.0, 1.0).astype(np.float32)
        y_shift = y_test.copy()
    else:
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
            "shape": list(X_train.shape[1:]),
        },
    )

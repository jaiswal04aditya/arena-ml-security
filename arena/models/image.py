"""Image model trainers: CPU-friendly ResNet-18 and small Vision Transformer (ViT)."""

from __future__ import annotations

from typing import Any

import numpy as np

from arena.core.config import ModelConfig
from arena.core.target import PyTorchTarget, SklearnTarget, Target
from arena.data.base import DatasetBundle


def _build_image_model(name: str, in_channels: int, img_size: int, num_classes: int) -> Any:
    import torch
    import torch.nn as nn

    if name in ("resnet18", "resnet"):
        class BasicBlock(nn.Module):
            def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
                super().__init__()
                self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(out_c)
                self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
                self.bn2 = nn.BatchNorm2d(out_c)
                self.skip: nn.Module = (
                    nn.Sequential(
                        nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                        nn.BatchNorm2d(out_c),
                    )
                    if stride != 1 or in_c != out_c
                    else nn.Identity()
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = torch.relu(self.bn1(self.conv1(x)))
                out = self.bn2(self.conv2(out))
                return torch.relu(out + self.skip(x))

        class CompactResNet18(nn.Module):
            """CIFAR/MNIST-adapted compact ResNet-18 (CPU-first)."""

            def __init__(self) -> None:
                super().__init__()
                self.stem = nn.Sequential(
                    nn.Conv2d(in_channels, 16, 3, padding=1, bias=False),
                    nn.BatchNorm2d(16),
                    nn.ReLU(),
                )
                self.layer1 = nn.Sequential(BasicBlock(16, 16), BasicBlock(16, 16))
                self.layer2 = nn.Sequential(BasicBlock(16, 32, stride=2), BasicBlock(32, 32))
                self.layer3 = nn.Sequential(BasicBlock(32, 64, stride=2), BasicBlock(64, 64))
                self.pool = nn.AdaptiveAvgPool2d((1, 1))
                self.fc = nn.Linear(64, num_classes)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = self.stem(x)
                x = self.layer1(x)
                x = self.layer2(x)
                x = self.layer3(x)
                x = self.pool(x).flatten(1)
                return self.fc(x)

        return CompactResNet18()

    if name in ("vit", "small_vit"):
        patch = 4 if img_size % 4 == 0 else 7
        if img_size % patch != 0:
            patch = 1
        n_patches = (img_size // patch) ** 2
        embed_dim = 48

        class SmallViT(nn.Module):
            """Lightweight Vision Transformer for CPU-first benchmarking."""

            def __init__(self) -> None:
                super().__init__()
                self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch, stride=patch)
                self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
                self.pos_embed = nn.Parameter(torch.randn(1, n_patches + 1, embed_dim) * 0.02)
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=embed_dim,
                    nhead=4,
                    dim_feedforward=embed_dim * 2,
                    dropout=0.0,
                    batch_first=True,
                )
                self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
                self.norm = nn.LayerNorm(embed_dim)
                self.head = nn.Linear(embed_dim, num_classes)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                b = x.shape[0]
                tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
                cls = self.cls_token.expand(b, -1, -1)
                seq = torch.cat([cls, tokens], dim=1) + self.pos_embed[:, : tokens.shape[1] + 1, :]
                seq = self.encoder(seq)
                return self.head(self.norm(seq[:, 0]))

        return SmallViT()

    if name in ("cnn", "simple_cnn"):
        return nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 16, num_classes),
        )

    raise ValueError(f"Unsupported image model: {name}")


def train_image_model(
    dataset: DatasetBundle,
    config: ModelConfig,
    seed: int = 42,
    device: str = "cpu",
    X_override: np.ndarray | None = None,
    y_override: np.ndarray | None = None,
) -> Target:
    """Train an image classifier (ResNet-18, small ViT, or CNN) and wrap as Target."""
    X_train = np.asarray(dataset.X_train if X_override is None else X_override, dtype=np.float32)
    y_train = np.asarray(dataset.y_train if y_override is None else y_override, dtype=int)
    name = config.name.lower()

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        # Fallback flattened logistic regression if torch is absent
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import FunctionTransformer

        flat = Pipeline(
            [
                ("flatten", FunctionTransformer(lambda x: np.asarray(x).reshape(len(x), -1))),
                ("clf", LogisticRegression(max_iter=300, random_state=seed)),
            ]
        )
        flat.fit(X_train, y_train)
        return SklearnTarget(
            flat,
            modality=dataset.modality,
            num_classes=dataset.num_classes,
            constraints=dataset.constraints,
            name=f"{dataset.name}_linear_fallback",
            metadata={"family": "sklearn", "model_name": "linear_fallback"},
        )

    torch.manual_seed(seed)
    in_ch, h, _w = X_train.shape[1:]
    model = _build_image_model(name, in_ch, h, dataset.num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(config.learning_rate or 3e-3))
    criterion = nn.CrossEntropyLoss()

    ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.int64)))
    loader = DataLoader(ds, batch_size=max(16, int(config.batch_size)), shuffle=True)
    epochs = max(1, int(config.epochs))

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            opt.step()
    model.eval()
    return PyTorchTarget(
        model,
        modality=dataset.modality,
        num_classes=dataset.num_classes,
        constraints=dataset.constraints,
        device=device,
        batch_size=max(32, int(config.batch_size)),
        name=f"{dataset.name}_{name}",
        metadata={"family": "pytorch", "model_name": name},
    )

"""
Скрипт обучения CNN на Fashion-MNIST и сохранения весов для веб-сервиса.

Запуск (из корня проекта):
    python train_model.py

В результате будет создан файл `fashion_mnist_cnn.pth`, который использует
класс `Predictor` из `model.py`.
"""

import random
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset

from model import CLASS_NAMES, Classifier


SEED: int = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _images_to_u8(images: object) -> np.ndarray:
    if isinstance(images, np.ndarray):
        arr = images
    else:
        arr = np.stack(images)
    return arr.astype(np.uint8)


def normalize_u8(images_u8: np.ndarray, mean: float, std: float) -> np.ndarray:
    images_f = images_u8.astype(np.float32) / 255.0
    images_f = (images_f - mean) / std
    return images_f[:, None, :, :]


class FashionMNISTFromNumpy(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        if x.ndim != 4:
            raise ValueError(f"Expected x to have shape [N,C,H,W], got {x.shape}")
        if y.ndim != 1:
            raise ValueError(f"Expected y to have shape [N], got {y.shape}")
        if x.shape[0] != y.shape[0]:
            raise ValueError("x and y must have the same length")

        self.x = torch.from_numpy(x).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self) -> int:
        return self.y.shape[0]

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]


def main() -> None:
    set_seed(SEED)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Using device: {device}")

    # 1. Загружаем датасет (то же самое, что в ноутбуке).
    ds = load_dataset("fashion_mnist")
    train_split = ds["train"].with_format("numpy")
    test_split = ds["test"].with_format("numpy")

    train_images_u8 = _images_to_u8(train_split["image"])
    train_labels_i64 = np.asarray(train_split["label"], dtype=np.int64)

    test_images_u8 = _images_to_u8(test_split["image"])
    test_labels_i64 = np.asarray(test_split["label"], dtype=np.int64)

    # 2. Train/val split.
    val_fraction: float = 0.10
    n_total = train_images_u8.shape[0]
    n_val = int(n_total * val_fraction)
    n_train = n_total - n_val

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n_total)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    train_images = train_images_u8[train_idx]
    train_labels = train_labels_i64[train_idx]
    val_images = train_images_u8[val_idx]
    val_labels = train_labels_i64[val_idx]

    # 3. Нормализация.
    train_images_f = train_images.astype(np.float32) / 255.0
    mean = float(train_images_f.mean())
    std = float(train_images_f.std() + 1e-7)
    print(f"Normalization (TRAIN): mean={mean:.6f}, std={std:.6f}")

    x_train = normalize_u8(train_images, mean, std)
    x_val = normalize_u8(val_images, mean, std)
    x_test = normalize_u8(test_images_u8, mean, std)

    y_train = train_labels.astype(np.int64)
    y_val = val_labels.astype(np.int64)
    y_test = test_labels_i64.astype(np.int64)

    # 4. DataLoaders.
    train_ds = FashionMNISTFromNumpy(x_train, y_train)
    val_ds = FashionMNISTFromNumpy(x_val, y_val)
    test_ds = FashionMNISTFromNumpy(x_test, y_test)

    batch_size: int = 128
    pin_memory: bool = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin_memory
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, pin_memory=pin_memory
    )

    # 5. Модель, лосс, оптимизатор (как в ноутбуке).
    model = Classifier(in_features=28 * 28, n_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=1e-3, weight_decay=1e-4
    )

    # 6. Обучение (кол-во эпох можно уменьшить/увеличить при желании).
    epochs: int = 5

    for epoch in range(1, epochs + 1):
        # ---- train
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_n = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            b = x.shape[0]
            train_loss_sum += float(loss.item()) * b
            train_correct += int((logits.argmax(dim=1) == y).sum().item())
            train_n += b

        train_loss = train_loss_sum / max(1, train_n)
        train_acc = train_correct / max(1, train_n)

        # ---- validation
        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_n = 0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                y = y.to(device)

                logits = model(x)
                loss = criterion(logits, y)

                b = x.shape[0]
                val_loss_sum += float(loss.item()) * b
                val_correct += int((logits.argmax(dim=1) == y).sum().item())
                val_n += b

        val_loss = val_loss_sum / max(1, val_n)
        val_acc = val_correct / max(1, val_n)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss {train_loss:.4f}, val loss {val_loss:.4f} | "
            f"train acc {train_acc:.4f}, val acc {val_acc:.4f}"
        )

    # 7. Быстрая проверка на тесте (не обязательно).
    model.eval()
    test_loss_sum = 0.0
    test_correct = 0
    test_n = 0

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = criterion(logits, y)

            b = x.shape[0]
            test_loss_sum += float(loss.item()) * b
            test_correct += int((logits.argmax(dim=1) == y).sum().item())
            test_n += b

    test_loss = test_loss_sum / max(1, test_n)
    test_acc = test_correct / max(1, test_n)
    print(f"\nTest loss: {test_loss:.4f}, test acc: {test_acc:.4f}")

    # 8. Сохраняем веса и статистики нормализации для Predictor.
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "mean": mean,
        "std": std,
        "class_names": CLASS_NAMES,
    }
    torch.save(checkpoint, "fashion_mnist_cnn.pth")
    print("\nSaved weights to 'fashion_mnist_cnn.pth'")


if __name__ == "__main__":
    main()


import io
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


CLASS_NAMES: List[str] = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


class Classifier(nn.Module):
    """
    CNN-классификатор для Fashion-MNIST.

    Архитектура полностью повторяет модель из ноутбука.
    """

    def __init__(self, in_features: int, n_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


@dataclass
class PredictionResult:
    class_index: int
    class_name: str
    confidence: float
    probabilities: List[float]


class Predictor:
    """
    Класс-обёртка над моделью, который:
    - загружает веса из файла;
    - делает предобработку изображения;
    - возвращает удобный результат предсказания.
    """

    def __init__(
        self,
        weights_path: str = "fashion_mnist_cnn.pth",
        device: Optional[str] = None,
    ) -> None:
        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        self.model = Classifier(in_features=28 * 28, n_classes=len(CLASS_NAMES))
        self.model.to(self.device)

        try:
            checkpoint = torch.load(weights_path, map_location=self.device)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Не найден файл весов '{weights_path}'. "
                f"Сначала обучите модель и сохраните веса."
            ) from exc

        # Поддерживаем как "голый" state_dict, так и словарь с метаданными.
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            self.mean = float(checkpoint.get("mean", 0.5))
            self.std = float(checkpoint.get("std", 0.5))
        else:
            state_dict = checkpoint
            # В ноутбуке mean/std считаются по train-сплиту; здесь задаём
            # дефолтные значения на случай отсутствия в чекпоинте.
            self.mean = 0.2860405969880829
            self.std = 0.3530242443084717

        self.model.load_state_dict(state_dict)
        self.model.eval()

    def _to_pil(self, data: Any) -> Image.Image:
        """
        Приводим произвольный вход к PIL.Image:
        - уже PIL.Image -> как есть
        - bytes/файлоподобный объект -> Image.open(...)
        - np.ndarray -> из массива
        """
        if isinstance(data, Image.Image):
            return data

        if isinstance(data, (bytes, bytearray)):
            return Image.open(io.BytesIO(data))

        if hasattr(data, "read"):
            # file-like объект
            return Image.open(data)

        if isinstance(data, np.ndarray):
            arr = data
            if arr.ndim == 2:
                # [H, W] grayscale
                return Image.fromarray(arr.astype(np.uint8), mode="L")
            if arr.ndim == 3 and arr.shape[2] in (1, 3, 4):
                # [H, W, C]
                arr_u8 = arr.astype(np.uint8)
                if arr_u8.shape[2] == 1:
                    arr_u8 = arr_u8[:, :, 0]
                    return Image.fromarray(arr_u8, mode="L")
                if arr_u8.shape[2] == 3:
                    return Image.fromarray(arr_u8, mode="RGB")
                if arr_u8.shape[2] == 4:
                    return Image.fromarray(arr_u8, mode="RGBA")

        raise TypeError(
            "Неподдерживаемый тип входных данных для предсказания. "
            "Ожидается PIL.Image, bytes, file-like объект или np.ndarray."
        )

    def _preprocess(self, img: Image.Image) -> torch.Tensor:
        """
        Преобразует входное изображение в батч тензоров [1, 1, 28, 28]
        с нормализацией, как в ноутбуке.
        """
        img = img.convert("L")
        img = img.resize((28, 28))
        arr = np.array(img).astype(np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        arr = arr[None, None, :, :]
        tensor = torch.from_numpy(arr).to(self.device)
        return tensor

    @torch.no_grad()
    def predict(self, data: Any) -> PredictionResult:
        """
        Главный метод, который используется в веб-сервисе.

        Args:
            data: изображение в одном из поддерживаемых форматов
                  (PIL.Image, bytes, file-like, np.ndarray).

        Returns:
            PredictionResult с индексом класса, названием и вероятностями.
        """
        img = self._to_pil(data)
        x = self._preprocess(img)

        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        class_index = int(probs.argmax())
        class_name = CLASS_NAMES[class_index]
        confidence = float(probs[class_index])

        return PredictionResult(
            class_index=class_index,
            class_name=class_name,
            confidence=confidence,
            probabilities=probs.tolist(),
        )


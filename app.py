import io

import numpy as np
import streamlit as st
from PIL import Image

from model import CLASS_NAMES, Predictor


st.set_page_config(
    page_title="Fashion-MNIST classifier",
    page_icon="🧥",
    layout="centered",
)

st.title("Классификатор одежды (Fashion-MNIST)")
st.markdown(
    """
Это веб-сервис на базе обученной CNN-модели из домашки по DL.

- Загрузи изображение предмета одежды (фото или картинку).
- Модель приведёт его к формату Fashion-MNIST (28×28, grayscale),
  нормализует так же, как в ноутбуке, и выдаст предсказание класса.
"""
)


@st.cache_resource(show_spinner="Загружаем веса модели...")
def get_predictor() -> Predictor:
    return Predictor(weights_path="fashion_mnist_cnn.pth")


uploaded_file = st.file_uploader(
    "Загрузите изображение одежды (PNG/JPEG)",
    type=["png", "jpg", "jpeg"],
)

col_brightness, col_button = st.columns([2, 1])
with col_brightness:
    brightness_factor = st.slider(
        "Фактор яркости (фича сервиса)",
        min_value=0.5,
        max_value=1.5,
        value=1.0,
        step=0.05,
        help="Можно посмотреть, как изменение яркости влияет на предсказание.",
    )
with col_button:
    run_prediction = st.button("Рассчитать", type="primary")


def adjust_brightness(img: Image.Image, factor: float) -> Image.Image:
    """Простая регулировка яркости через умножение пикселей."""
    arr = np.array(img).astype(np.float32)
    arr = arr * factor
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


if run_prediction:
    if uploaded_file is None:
        st.error("Сначала загрузите изображение.")
    else:
        try:
            raw_bytes = uploaded_file.read()
            img = Image.open(io.BytesIO(raw_bytes))

            st.subheader("Входное изображение")
            st.image(img, caption="Оригинал", use_column_width=True)

            # Фича: управляем яркостью слайдером.
            if brightness_factor != 1.0:
                img = adjust_brightness(img, brightness_factor)
                st.image(
                    img,
                    caption=f"После изменения яркости (x{brightness_factor:.2f})",
                    use_column_width=True,
                )

            predictor = get_predictor()
            result = predictor.predict(img)

            st.subheader("Результат предсказания")
            st.markdown(
                f"**Предсказанный класс:** {result.class_name} "
                f"(`{result.class_index}`)"
            )
            st.markdown(
                f"**Уверенность модели:** {result.confidence * 100:.2f}%"
            )

            st.subheader("Распределение вероятностей по классам")
            prob_data = {
                "Класс": CLASS_NAMES,
                "Вероятность": result.probabilities,
            }
            st.bar_chart(
                data=prob_data,
                x="Класс",
                y="Вероятность",
            )

        except FileNotFoundError as e:
            st.error(
                "Не найден файл весов модели. "
                "Сначала запустите скрипт `train_model.py`, "
                "чтобы обучить модель и сохранить веса."
            )
            st.exception(e)
        except Exception as e:  # noqa: BLE001
            st.error(
                "Произошла ошибка при обработке изображения или предсказании."
            )
            st.exception(e)


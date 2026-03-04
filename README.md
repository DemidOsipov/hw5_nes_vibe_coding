# Fashion-MNIST Streamlit Service

Короткий учебный проект: веб-сервис на Streamlit для классификации одежды из датасета Fashion-MNIST с помощью сверточной нейросети.

## Обзор файлов

- `template_completed.ipynb` — исходный ноутбук с полным пайплайном обучения и анализа.
- `model.py` — определение CNN (`Classifier`) и класс `Predictor` с методом `predict(data)` для загрузки весов и получения предсказаний.
- `train_model.py` — скрипт обучения на Fashion-MNIST и сохранения весов в файл `fashion_mnist_cnn.pth`.
- `app.py` — веб-интерфейс на Streamlit: загрузка изображения одежды, кнопка **"Рассчитать"**, вывод класса и распределения вероятностей, слайдер яркости как дополнительная фича.
- `requirements.txt` — список Python-зависимостей для запуска сервиса.
- `Dockerfile` — Docker-образ для запуска Streamlit-приложения.
- `bag.jpg` — пример изображения сумки (класс **Bag**) для тестирования сервиса.

## Быстрый старт (локально)

```bash
pip install -r requirements.txt
python train_model.py          # обучаем модель и сохраняем веса
streamlit run app.py           # запускаем веб-интерфейс на http://localhost:8501
```

## Быстрый старт (Docker)

```bash
python train_model.py          # сначала сохраняем веса внутрь папки проекта
docker build -t hw5-fashion-mnist .
docker run -p 8501:8501 hw5-fashion-mnist
```


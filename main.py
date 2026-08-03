from pathlib import Path

from config import config
from grid import get_best_params
from train_ml import train_ml
from predict_ml import predict_ml
from train_nn import train_nn
from predict_nn import predict_nn

# Создаём каталоги для сохранения моделей, если они ещё отсутствуют.
if not Path(config.paths.path_to_best_ml_model).exists():
    Path(config.paths.path_to_best_ml_model).mkdir(parents=True, exist_ok=True)

if not Path(config.paths.path_to_best_nn_model).exists():
    Path(config.paths.path_to_best_nn_model).mkdir(parents=True, exist_ok=True)

# Запускаем выбранный этап работы с классическими ML-моделями.
if config.general.ml_status:
    if config.general.ml_status == 'grid':
        # Подбор оптимальных гиперпараметров модели.
        get_best_params()
    elif config.general.ml_status == 'train':
        # Обучение классической ML-модели.
        train_ml()
    elif config.general.ml_status == 'predict':
        # Формирование предсказаний классической ML-моделью.
        predict_ml()
    else:
        raise ValueError("Неверное значение 'ml_status' в конфигурации. Ожидается 'grid', 'train' или 'predict'.")

# Запускаем выбранный этап работы с нейронной сетью.
if config.general.nn_status:
    if config.general.nn_status == 'train':
        # Обучение нейронной сети.
        train_nn()
    elif config.general.nn_status == 'predict':
        # Формирование предсказаний нейронной сетью.
        predict_nn()
    else:
        raise ValueError("Неверное значение 'nn_status' в конфигурации. Ожидается 'train' или 'predict'.") 
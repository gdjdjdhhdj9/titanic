import pandas as pd
import joblib
from pathlib import Path

from feature_engineering import engineer_features
from config import config


def predict_ml(): 
    # Загружаем сохранённую классическую ML-модель.
    model = joblib.load(Path(config.paths.path_to_best_ml_model) / 'best_model.pkl')

    # Читаем тестовый набор и применяем к нему те же преобразования признаков.
    test_data = pd.read_csv(Path(config.paths.path_to_test_data))
    y_pred = (model.predict(engineer_features(test_data)))

    # Формируем таблицу в формате, необходимом для отправки результатов.
    submission = pd.DataFrame({
        "PassengerId": test_data["PassengerId"],
        "Survived": y_pred
    })

    # Сохраняем предсказания без индекса DataFrame.
    submission.to_csv(Path(config.paths.path_to_ml_submission), index=False)

    print("Файл submission.csv успешно создан!")

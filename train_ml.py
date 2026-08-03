import joblib
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier

from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from feature_engineering import get_prepared_data
from config import config


# Подготавливаем данные и общий препроцессор для обучения моделей.
X_train, X_test, y_train, y_test, preprocessor, categorical_columns = get_prepared_data()

def train_ml(): 
    # CatBoost обрабатывает категориальные признаки самостоятельно.
    if config.ml.best_model['name'] == 'CatBoostClassifier':
        # Передаём список категориальных столбцов непосредственно в модель.
        model = CatBoostClassifier(**config.ml.best_model['params'], cat_features = categorical_columns.tolist())
        pipe = Pipeline([
            ('model', model),
        ])
    else:
        # Сопоставляем название из конфигурации с классом выбранной модели.
        models_mapping = {
            'CatBoostClassifier': CatBoostClassifier,
            'LogisticRegression': LogisticRegression,
            'KNeighborsClassifier': KNeighborsClassifier,
            'DecisionTreeClassifier': DecisionTreeClassifier,
            'ExtraTreesClassifier': ExtraTreesClassifier,
            'GradientBoostingClassifier': GradientBoostingClassifier,
            'RandomForestClassifier': RandomForestClassifier,
            'XGBClassifier': XGBClassifier,
            'LGBMClassifier': LGBMClassifier
        }

        # Создаём модель с лучшими параметрами, найденными на этапе GridSearchCV.
        model_class = models_mapping[config.ml.best_model['name']]
        model = model_class(**config.ml.best_model['params'])
        pipe = Pipeline([
            ('preprocessor', preprocessor),
            ('model', model),
        ])

    # Обучаем единый конвейер, включающий препроцессинг при необходимости.
    pipe.fit(X_train, y_train)
    # Сохраняем обученный конвейер для последующих предсказаний.
    joblib.dump(pipe, Path(config.paths.path_to_best_ml_model) / 'best_model.pkl')
    print("Модель успешно обучена и сохранена!")

    # Оцениваем качество обученной модели на отложенной тестовой выборке.
    acc = pipe.score(X_test,y_test)
    print('Финальная метрика равна:', acc)

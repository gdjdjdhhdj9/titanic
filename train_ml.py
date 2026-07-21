import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, train_test_split

from feature_engineering import engineer_features
from preprocessing import create_preprocessor
from models_list import models

from config import config



def train_model():
    data = pd.read_csv(Path(config.paths.path_to_train_data))

    X = engineer_features(data.drop('Survived', axis=1))
    y = data['Survived']

    X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    shuffle=True,
    stratify=y,
    random_state=42,
)
    
    numeric_columns = X_train.select_dtypes(include=['number']).columns
    categorical_columns = X_train.select_dtypes(include=['object', 'string']).columns

    preprocessor = create_preprocessor(X_train, categorical_columns, numeric_columns)

    results = []

    best_score = None

    output_dir = Path(config.paths.path_to_best_ml_model)
    output_dir.mkdir(parents=True, exist_ok=True)

    for i, (name,(model,params)) in enumerate(models.items(), 1):
        print(f"\n{'='*60}")
        print(f"[{i}/{len(models)}] Обучение модели: {name}")
        print(f"Количество комбинаций параметров: {len(params) if isinstance(params, list) else 'N/A'}")
        print('='*60)

        if name == 'CatBoostClassifier':
            pipe = Pipeline([
                ('model', model),
            ])

            grid = GridSearchCV(pipe, params, cv=5, scoring='accuracy', n_jobs=1, verbose=3)
            print("Запуск GridSearchCV с cat_features...")
            grid.fit(X_train, y_train, model__cat_features = categorical_columns.tolist())
        else:
            pipe = Pipeline([
                ('preprocessor', preprocessor),
                ('model', model),
            ])

            grid = GridSearchCV(pipe, params, cv=5, scoring='accuracy', n_jobs=1, verbose=3)
            print("Запуск GridSearchCV...")
            grid.fit(X_train, y_train)
        
        print(f"\n✓ Модель {name} обучена")
        print(f"  Лучшие параметры: {grid.best_params_}")
        print(f"  Лучший результат: {grid.best_score_:.2f}")

        results.append({
            'model': name,
            'best_cv_score': grid.best_score_,
            'test_score': grid.score(X_test, y_test),
            'best_params': grid.best_params_,
            'best_estimator': grid.best_estimator_
        })

        if best_score is None or grid.best_score_ > best_score:
            best_score = grid.best_score_
            joblib.dump(grid.best_estimator_, output_dir / 'best_model.pkl')
            print(f"⭐ Сохранена как лучшая модель!")


    print(f"\n{'='*60}")
    print("✓ Обучение завершено. Рассчитываем финальные метрики...")
    print('='*60)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

from feature_engineering import get_prepared_data
from models_list import models
from config import config
from save_best_ml_params import save_best_params


def get_best_params():
    results = []
    best_score = None

    # Получаем данные, препроцессор.
    X_train, X_test, y_train, y_test, preprocessor, categorical_columns = get_prepared_data()

    # Перебираем все модели и их сетки гиперпараметров.
    for i, (name,(model,params)) in enumerate(models.items(), 1):
            print(f"\n{'='*60}")
            print(f"[{i}/{len(models)}] Обучение модели: {name}")
            print(f"Количество комбинаций параметров: {len(params) if isinstance(params, list) else 'N/A'}")
            print('='*60)

            # CatBoost самостоятельно обрабатывает категориальные признаки,
            # поэтому предварительное преобразование данных ему не требуется.
            if name == 'CatBoostClassifier':
                pipe = Pipeline([
                    ('model', model),
                ])

                grid = GridSearchCV(pipe, params, cv=config.ml.grid.cv, scoring='accuracy', n_jobs=config.ml.grid.n_jobs, verbose=config.ml.grid.verbose)
                print("Запуск GridSearchCV с cat_features...")
                grid.fit(X_train, y_train, model__cat_features = categorical_columns.tolist())
            else:
                # Для остальных моделей сначала применяем общий препроцессор.
                pipe = Pipeline([
                    ('preprocessor', preprocessor),
                    ('model', model),
                ])

                grid = GridSearchCV(pipe, params, cv=config.ml.grid.cv, scoring='accuracy', n_jobs=config.ml.grid.n_jobs, verbose=config.ml.grid.verbose)
                print("Запуск GridSearchCV...")
                grid.fit(X_train, y_train)
            
            # Выводим итоги поиска для текущей модели.
            print(f"\n Модель {name} обучена")
            print(f" Лучшие параметры: {grid.best_params_}")
            print(f" Лучший результат: {grid.best_score_:.2f}")

            # Сохраняем показатели и лучший объект модели для последующего сравнения.
            results.append({
                'model': name,
                'best_cv_score': grid.best_score_,
                'test_score': grid.score(X_test, y_test),
                'best_params': grid.best_params_,
                'best_estimator': grid.best_estimator_
            })

            # Обновляем и сохраняем параметры модели с наивысшим CV-результатом.
            if best_score is None or grid.best_score_ > best_score:
                best_score = grid.best_score_

                save_best_params(name, grid.best_params_) 

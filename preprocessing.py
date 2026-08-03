import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder, TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer


def create_preprocessor(X, categorical_columns, numeric_columns):
    # Разделяем категориальные признаки по числу уникальных значений.
    low_card_cols = [
        col for col in categorical_columns
        if X[col].nunique() < 5
    ]

    high_card_cols = [
        col for col in categorical_columns
        if X[col].nunique() >= 5
    ]

    # Для числовых признаков заполняем пропуски медианой и выполняем масштабирование.
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])

    # Один и тот же способ заполнения пропусков используется для всех категорий.
    categorical_imputer = SimpleImputer(strategy='constant', fill_value='missing')  

    # Объединяем преобразования для категориальных и числовых столбцов.
    preprocessor = ColumnTransformer(
        transformers=[
            # Низкокардинальные категории кодируем отдельными бинарными признаками.
            ('onehot', Pipeline([
                ('imputer', categorical_imputer),
                ('encoder', OneHotEncoder(
                drop='first',
                handle_unknown='ignore',
                sparse_output=False
            ))
            ]), low_card_cols),

            # Для высококардинальных категорий применяем target encoding.
            ('target', Pipeline([
                ('imputer', categorical_imputer),
                ('target',  TargetEncoder(
                target_type='binary',
                random_state=42
            ))]), high_card_cols),

            # Числовые признаки обрабатываем отдельным конвейером.
            ('numeric', numeric_transformer, numeric_columns)
        ],
        verbose_feature_names_out=False
    )

    return preprocessor

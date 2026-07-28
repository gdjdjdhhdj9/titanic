import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.pipeline import Pipeline

from feature_engineering import get_prepared_data
from config import config

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier

from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier





X_train, X_test, y_train, y_test, preprocessor, categorical_columns = get_prepared_data()

def train_ml(): 
    if config.ml.best_model['name'] == 'CatBoostClassifier':
        model = CatBoostClassifier(**config.ml.best_model['params'],cat_features = categorical_columns.tolist())
        pipe = Pipeline([
            ('model', model),
        ])
    else:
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

        model_class = models_mapping[config.ml.best_model['name']]
        model = model_class(**config.ml.best_model['params'])
        pipe = Pipeline([
            ('preprocessor', preprocessor),
            ('model', model),
        ])

    pipe.fit(X_train, y_train)
    joblib.dump(pipe, Path(config.paths.path_to_best_ml_model) / 'best_model.pkl')
    print("Модель успешно обучена и сохранена!")

    acc = pipe.score(X_test,y_test)
    print('Финальная метрика равна:', acc)

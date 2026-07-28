import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier

from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


models = {
    'LogisticRegression': (
        LogisticRegression(max_iter=1000, random_state=42),
        {
            'model__C': [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
            'model__solver': ['lbfgs', 'liblinear'],
            'model__max_iter': [100, 300, 1000],
        }

        # Best params
        # {
        #   'model__C': [0.1], 
        #   'model__max_iter': [100], 
        #   'model__solver': ['lbfgs'],
        # }
    ),

    'KNeighborsClassifier': (
        KNeighborsClassifier(),
        {
            'model__n_neighbors': [3, 5, 7, 9, 11, 15],
            'model__weights': ['uniform', 'distance'],
            'model__metric': ['euclidean', 'manhattan', 'minkowski'],
        }

        # Best params
        # {
        #     'model__metric': ['manhattan'],
        #     'model__n_neighbors': [15],
        #     'model__weights': ['distance']
        # }
    ),

    'DecisionTreeClassifier': (
        DecisionTreeClassifier(random_state=42),
        {
            'model__criterion': ['gini', 'entropy'],
            'model__max_depth': [3, 5, 7, 9, None],
            'model__min_samples_split': [2, 5, 10],
            'model__min_samples_leaf': [1, 2, 4],
            'model__max_leaf_nodes': [None, 10, 20, 50],
        }

        # Best params
        # {
        #   'model__criterion': ['gini'], 
        #   'model__max_depth': [9], 
        #   'model__max_leaf_nodes': [20], 
        #   'model__min_samples_leaf': [2], 
        #   'model__min_samples_split': [5],
        # }
    ),

    'RandomForestClassifier': (
        RandomForestClassifier(random_state=42),
        {
            'model__n_estimators': [50, 100, 200, 300],
            'model__max_depth': [None, 5, 10, 15, 20],
            'model__min_samples_leaf': [1, 2, 4],
            'model__min_samples_split': [2, 5, 10],
            'model__max_features': ['sqrt', 'log2', 0.8, 1.0],
        }

        # Best params
        # {
        #     'model__max_depth': [None],
        #     'model__max_features': [1.0],
        #     'model__min_samples_leaf': [4],
        #     'model__min_samples_split': [2],
        #     'model__n_estimators': [200]
        # }
    ),

    'ExtraTreesClassifier': (
        ExtraTreesClassifier(random_state=42),
        {
            'model__n_estimators': [50, 100, 200, 300],
            'model__max_depth': [None, 5, 10, 15, 20],
            'model__min_samples_leaf': [1, 2, 4],
            'model__min_samples_split': [2, 5, 10],
            'model__max_features': ['sqrt', 'log2', 0.8, 1.0],
        }

        # Best params
        # {
        #     'model__max_depth': [None],
        #     'model__max_features': [0.8],
        #     'model__min_samples_leaf': [2],
        #     'model__min_samples_split':[2],
        #     'model__n_estimators': [50]
        # }
    ),

    'GradientBoostingClassifier': (
        GradientBoostingClassifier(random_state=42),
        {
            'model__n_estimators': [50, 100, 200, 500],
            'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
            'model__max_depth': [3, 5, 7],
            'model__subsample': [0.6, 0.8, 1.0],
            'model__max_features': ['sqrt', 'log2', None],
        }

        # Best params
        # {
        #     'model__learning_rate': [0.1],
        #     'model__max_depth': [3],
        #     'model__max_features': [None],
        #     'model__n_estimators': [100],
        #     'model__subsample': [0.8]
        # }
    ),

    'XGBClassifier' :(
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
            verbosity=0,
        ),
        {
            'model__n_estimators': [50, 100, 200, 300],
            'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
            'model__max_depth': [3, 5, 7, 9],
            'model__subsample': [0.6, 0.8, 1.0],
            'model__colsample_bytree': [0.6, 0.8, 1.0],
            'model__gamma': [0, 0.1, 0.2],
        },

        # Best params
        # {
        #     'model__colsample_bytree': [1.0],
        #     'model__gamma': [0],
        #     'model__learning_rate': [0.05],
        #     'model__max_depth': [3],
        #     'model__n_estimators': [300],
        #     'model__subsample': [1.0]
        # }
    ),
    'LGBMClassifier':(
        LGBMClassifier(
            objective="binary",
            random_state=42,
            n_jobs=1,
            verbose=-1,
        ),
        {
            'model__n_estimators': [50, 100, 200, 300],
            'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
            'model__max_depth': [-1, 3, 5, 7, 9],
            'model__num_leaves': [20, 31, 40],
            'model__min_child_samples': [20, 30, 40],
            'model__subsample': [0.6, 0.8, 1.0],
            'model__colsample_bytree': [0.6, 0.8, 1.0],
        },

        # Best params
        # {
        #     'model__colsample_bytree': [0.6],
        #     'model__learning_rate': [0.1],
        #     'model__max_depth': [-1],
        #     'model__min_child_samples': [20],
        #     'model__n_estimators': [100],
        #     'model__num_leaves': [20],
        #     'model__subsample': [0.6]
        # }
    ),

    'CatBoostClassifier':(
        CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="Accuracy",
            random_seed=42,
            thread_count=1,
            verbose=0,
            allow_writing_files=False,
            nan_mode='Min'
        ),
        {
            'model__iterations': [100, 200, 300, 500],
            'model__learning_rate': [0.05, 0.1, 0.2],
            'model__depth': [3, 5, 7, 9],
            'model__l2_leaf_reg': [1, 3, 5, 7],
            'model__random_strength': [0.5, 1, 2],
            'model__border_count': [32, 64, 128],
        }

        # Best params
        # {
        #     'model__border_count': [64], 
        #     'model__depth': [3], 
        #     'model__iterations': [200], 
        #     'model__l2_leaf_reg': [3], 
        #     'model__learning_rate': [0.2], 
        #     'model__random_strength': [0.5],
        # }
    ),
}

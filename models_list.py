import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier

from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier



models = {
    'logreg': (
        LogisticRegression(max_iter=1000, random_state=42),
        {
            'model__C': np.arange(0.05, 10.05, 0.05),
            'model__solver': ['lbfgs', 'liblinear']
        }

        # Best params
        # {
        #     'model__C': [np.float64(0.1)], 
        #     'model__solver': ['liblinear']
        # }
    ),

    'tree': (
        DecisionTreeClassifier(random_state=42),
        {
            'model__criterion': ['gini', 'entropy'],
            'model__max_depth': np.linspace(3, 15, 10, dtype=int),
            'model__min_samples_leaf': np.linspace(1, 10, 10, dtype=int),
            'model__min_samples_split': np.linspace(2, 20, 10, dtype=int),
            'model__max_leaf_nodes': [None, 5, 10, 20, 50, 100],
        }

        # Best params
        # {
        #     'model__criterion': ['gini'],
        #     'model__max_depth': [np.int64(8)],
        #     'model__max_leaf_nodes': [20],
        #     'model__min_samples_leaf': [np.int64(4)],
        #     'model__min_samples_split': [np.int64(10)]
        # }
        ),

    'KNN': (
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

    'forest': (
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

    'extra_trees': (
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

    'gradient_boosting': (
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
            'model__iterations': [100, 200, 300, 500, 1000],
            'model__learning_rate': [0.01, 0.05, 0.1, 0.2],
            'model__depth': [3, 5, 7, 9],
            'model__l2_leaf_reg': [1, 3, 5, 10],
            'model__random_strength': [0.1, 0.5, 1, 2],
            'model__border_count': [32, 64, 128, 254],
        }

        # {
        #     'model__iterations': [300],
        #     'model__learning_rate': [0.07,],
        #     'model__depth': [7],
        #     'model__l2_leaf_reg': [7],
        #     'model__random_strength': [0.7],
        #     'model__border_count': [128],
        # }
    ),
}

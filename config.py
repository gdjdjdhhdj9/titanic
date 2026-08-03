from omegaconf import OmegaConf
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

config = {
    "general": {
        "seed": 42,
        "ml_status": "",  #grid , train , predict 
        "nn_status": "predict" #train , predict 
    },
    "paths": {
        "path_to_train_data": "D:/проекты/титаник/data/train.csv",
        "path_to_test_data": "D:/проекты/титаник/data/test.csv",
        "path_to_best_nn_model": "D:/проекты/титаник/models/nn",
        "path_to_best_ml_model": "D:/проекты/титаник/models/ml",
        "path_to_preprocessor": "D:/проекты/титаник/models/nn/preprocessor.pkl",
        "path_to_ml_submission": "D:/проекты/титаник/data/ml_submission/submission.csv",
        "path_to_nn_submission": "D:/проекты/титаник/data/nn_submission/submission.csv"
    },
    "nn": {
        "training": {
            "num_epochs": 5000,
            "early_stopping_epochs": 1000
        },
        "dataloader_params": {
            "batch_size": 64,
            "shuffle": False
        },
        "optimizer": {
            "name": "AdamW",
            "params": {
                "lr": 0.001,
                "weight_decay": 0.05
            }
        },
        "scheduler": {
            "name": "ReduceLROnPlateau",
            "params": {
                "mode": "min",
                "factor": 0.5,
                "patience": 5,
                "eps": 1e-06
            }
        },
        "loss": {
            "name": "CrossEntropyLoss",
            "params": {}
        }
    },
    "ml": {
        "grid": {
            "cv": 5,
            "verbose": 3,
            "n_jobs": 1
        },
        "best_model": {
            "name": "CatBoostClassifier",
            "params": {
                "border_count": 32,
                "depth": 5,
                "iterations": 200,
                "l2_leaf_reg": 1,
                "learning_rate": 0.1,
                "random_strength": 0.5
            }
        }
    }
}

config = OmegaConf.create(config)

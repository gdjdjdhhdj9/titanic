from omegaconf import OmegaConf

config = {
    'general': {
        'seed': 42,
    },
    'paths': {
        'path_to_train_data': 'D:/проекты/титаник/data/train.csv',
        'path_to_test_data': 'D:/проекты/титаник/data/test.csv',
        'path_to_best_nn_model': 'D:/проекты/титаник/models/nn', 
        'path_to_best_ml_model': 'D:/проекты/титаник/models/ml', 
        'path_to_preprocessor': 'D:/проекты/титаник/models/nn/preprocessor.pkl',
        'path_to_ml_submission': 'D:/проекты/титаник/data/ml_submission/submission.csv',
        'path_to_nn_submission': 'D:/проекты/титаник/data/nn_submission/submission.csv',

    },
    'training': {
        'num_epochs': 5000,
        'early_stopping_epochs': 1000,
    },
    'dataloader_params': {
        'batch_size': 64,
        'shuffle': False,
    },
    'optimizer': {
        'name': 'AdamW',
        'params': {
            'lr': 0.001,
            'weight_decay' : 0.05,
        },
    },
    'scheduler': {
        'name': 'ReduceLROnPlateau', 
        'params': {
            'mode' : 'min',
            'factor' : 0.5,  
            'patience' : 5,
            'eps': 1e-6,
        }
    },
    'loss': {
        'name': 'CrossEntropyLoss',
        'params': {
            # 's': 45,
            # 'm': 0.4,
            # 'crit': 'bce',
            # 'class_weights_norm': "batch",
        }
    },

}

config = OmegaConf.create(config)
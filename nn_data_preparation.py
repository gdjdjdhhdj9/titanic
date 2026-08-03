import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import DataLoader, TensorDataset

from config import config
from feature_engineering import engineer_features
from preprocessing import create_preprocessor


def prepare_data(train, data):
    # В режиме обучения формируем три выборки и соответствующие DataLoader.
    if train:
        # Отделяем целевую переменную от исходных признаков и создаём новые признаки.
        X = engineer_features(data.drop('Survived', axis=1))
        y = data['Survived']

        # Выделяем 10 % данных для финальной тестовой выборки, затем — валидационную.
        X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.1, random_state=config.general.seed, stratify=y)
        X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=(0.2/0.9), random_state=config.general.seed, stratify=y_temp)

        # Определяем типы признаков для последующей настройки препроцессора.
        numeric_columns = X_train.select_dtypes(include=['number']).columns
        categorical_columns = X_train.select_dtypes(include=['object', 'string']).columns

        # Создаём общий препроцессор на основе обучающей выборки.
        preprocessor = create_preprocessor(X_train, categorical_columns, numeric_columns)
        
        # Используем GPU при его доступности, иначе выполняем вычисления на CPU.
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Фиксируем генератор случайных чисел для воспроизводимого перемешивания данных.
        generator = torch.Generator().manual_seed(config.general.seed)

        # Применяем препроцессор
        X_train_processed = preprocessor.fit_transform(X_train, y_train)
        X_val_processed = preprocessor.transform(X_val)
        X_test_processed = preprocessor.transform(X_test)

        # Сохраняем обученный препроцессор для обработки данных во время инференса.
        joblib.dump(preprocessor, Path(config.paths.path_to_preprocessor))

        # Преобразуем данные в тензоры PyTorch
        X_train_tensor = torch.tensor(X_train_processed, dtype=torch.float32).to(device)
        y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1).to(device)

        X_val_tensor = torch.tensor(X_val_processed, dtype=torch.float32).to(device)
        y_val_tensor = torch.tensor(y_val.values, dtype=torch.float32).unsqueeze(1).to(device)

        X_test_tensor = torch.tensor(X_test_processed, dtype=torch.float32).to(device)
        y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1).to(device)

        # Создаем TensorDataset
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

        # Объединяем тензоры в мини-батчи для обучения, валидации и тестирования.
        train_loader = DataLoader(dataset=train_dataset, batch_size=config.nn.dataloader_params.batch_size, shuffle=True, generator=generator)
        val_loader = DataLoader(dataset=val_dataset, batch_size=config.nn.dataloader_params.batch_size, shuffle=config.nn.dataloader_params.shuffle)
        test_loader = DataLoader(dataset=test_dataset, batch_size=config.nn.dataloader_params.batch_size, shuffle=config.nn.dataloader_params.shuffle)
        
        return train_loader, val_loader, test_loader
    
    else:
        # В режиме инференса сохраняем идентификаторы пассажиров для итогового файла.
        test_ids = data['PassengerId']

        # Загружаем препроцессор, сохранённый на этапе обучения.
        preprocessor = joblib.load(Path(config.paths.path_to_preprocessor))

        # Предобработка тестовых данных
        X_test_final = engineer_features(data)

        X_test_processed_final = preprocessor.transform(X_test_final)

        # Конвертируем в тензор
        X_test_tensor_final = torch.tensor(X_test_processed_final, dtype=torch.float32)

        return X_test_tensor_final, test_ids

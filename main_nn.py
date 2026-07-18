import numpy as np
import pandas as pd
from pathlib import Path
import joblib

import torch
import torch.nn as nn

from train_nn_model import train_nn_model
from nn_model import MyNN
from nn_data_preparation import DataPreparation
from config import config


if not Path(config.paths.path_to_best_model).exists() or not any(Path(config.paths.path_to_best_model).glob("*.pt")):
    Path(config.paths.path_to_best_model).mkdir(parents=True, exist_ok=True)
    train_nn_model()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

X_test_tensor_final, test_ids = DataPreparation(train=False).prepare_data(pd.read_csv('data/test.csv'))
print("Данные готовы к предсказанию.")

model = MyNN(X_test_tensor_final.shape[1], 2).to(device)

model.load_state_dict(torch.load(f'{Path(config.paths.path_to_best_model)}/best_nn_model.pt', map_location=device))
model.eval()
with torch.no_grad():
    # Получаем предсказания
    final_preds = model(X_test_tensor_final).argmax(dim=1).numpy()

# Создаем DataFrame для отправки
submission = pd.DataFrame({
    'PassengerId': test_ids,
    'Survived': final_preds
})

# Сохраняем в CSV
submission.to_csv('data/nn_submission/submission.csv', index=False)

print("Файл submission.csv успешно создан!")

import pandas as pd
from pathlib import Path

import torch

from nn_model import MyNN
from nn_data_preparation import prepare_data
from config import config

def predict_nn():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_test_tensor_final, test_ids = prepare_data(False, pd.read_csv(Path(config.paths.path_to_test_data)))
    X_test_tensor_final = X_test_tensor_final.to(device)
    print("Данные готовы к предсказанию.")

    model = MyNN(X_test_tensor_final.shape[1], 2).to(device)

    model.load_state_dict(torch.load(f'{Path(config.paths.path_to_best_nn_model)}/best_model.pt', map_location=device))
    model.eval()
    with torch.no_grad():
        # Получаем предсказания
        final_preds = model(X_test_tensor_final).argmax(dim=1).cpu().numpy()

    # Создаем DataFrame для отправки
    submission = pd.DataFrame({
        'PassengerId': test_ids,
        'Survived': final_preds
    })

    # Сохраняем в CSV
    submission.to_csv(Path(config.paths.path_to_nn_submission), index=False)

    print("Файл submission.csv успешно создан!")
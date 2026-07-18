import numpy as np
import pandas as pd

from pathlib import Path
import joblib

from train_model import train_model
from prepare_data import prepare_data

path_to_ml_model = Path('best_ml_model')

if not path_to_ml_model.exists() or not any(path_to_ml_model.iterdir()):
    path_to_ml_model.mkdir(parents=True, exist_ok=True)
    train_model()

model = joblib.load(path_to_ml_model / 'best_model.pkl')

test_data = pd.read_csv('data/test.csv')
y_pred = np.expm1(model.predict(prepare_data(test_data)))

submission = pd.DataFrame({
    "PassengerId": test_data["PassengerId"],
    "Survived": y_pred
})

submission_path = 'data/ml_submission/submission.csv'
submission.to_csv(submission_path, index=False)

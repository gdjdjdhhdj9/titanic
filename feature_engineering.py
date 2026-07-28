import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from preprocessing import create_preprocessor
from config import config

def engineer_features(data:pd.DataFrame) -> pd.DataFrame:
    X = data.copy()
    X = X.drop(['PassengerId','Name'], axis=1, errors='ignore')

    X[['Cabin_letter', 'Cabin_number']] = X['Cabin'].str.extract(r'([A-Za-z]+)(\d+)')
    X['Cabin_letter'] = X['Cabin_letter'].fillna('Cabin_unknown')
    X['Cabin_number'] = X['Cabin_number'].fillna(0).astype(int)

    X['Ticket_num'] = X['Ticket'].str.split(' ').str[-1]
    X['Ticket_prefix'] = X['Ticket'].str.extract(r'^(.*)\s')[0]
    X['Ticket_prefix'] = X['Ticket_prefix'].fillna('NoPrefix')
    X.loc[X['Ticket_num'] == 'LINE', 'Ticket_prefix'] = 'LINE'
    X.loc[X['Ticket_num'] == 'LINE', 'Ticket_num'] = 0
    X['Ticket_num'] = X['Ticket_num'].astype(int)

    X['Pclass'] ='Pclass' + X['Pclass'].astype(str)

    X = X.drop(['Cabin','Ticket'], axis=1, errors='ignore')

    categorical_colums = X.select_dtypes(include=['object', 'string', 'category']).columns
    for col in categorical_colums:
        X[col] = X[col].fillna(f'missing')

    return X


def get_prepared_data():
    data = pd.read_csv(Path(config.paths.path_to_train_data))

    # 2. Генерация признаков
    X = engineer_features(data.drop('Survived', axis=1))
    y = data['Survived']
    
    # 3. Разделение на выборки
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.3,
        shuffle=True,
        stratify=y,
        random_state=42
    )
    
    # 4. Определение типов колонок
    numeric_columns = X_train.select_dtypes(include=['number']).columns
    categorical_columns = X_train.select_dtypes(include=['object', 'string']).columns
    
    # 5. Создание препроцессора
    preprocessor = create_preprocessor(X_train, categorical_columns, numeric_columns)
    
    # Возвращаем всё в виде словаря или кортежа
    return X_train, X_test, y_train, y_test, preprocessor, categorical_columns
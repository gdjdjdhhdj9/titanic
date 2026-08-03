import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from preprocessing import create_preprocessor
from config import config

def engineer_features(data:pd.DataFrame) -> pd.DataFrame:
    X = data.copy()
    # Идентификатор и полное имя пассажира не используются как признаки модели.
    X = X.drop(['PassengerId','Name'], axis=1, errors='ignore')

    # Разделяем каюту на буквенное обозначение палубы и её числовой номер.
    X[['Cabin_letter', 'Cabin_number']] = X['Cabin'].str.extract(r'([A-Za-z]+)(\d+)')
    X['Cabin_letter'] = X['Cabin_letter'].fillna('Cabin_unknown')
    X['Cabin_number'] = X['Cabin_number'].fillna(0).astype(int)

    # Выделяем из билета числовую часть и префикс.
    X['Ticket_num'] = X['Ticket'].str.split(' ').str[-1]
    X['Ticket_prefix'] = X['Ticket'].str.extract(r'^(.*)\s')[0]
    X['Ticket_prefix'] = X['Ticket_prefix'].fillna('NoPrefix')
    X.loc[X['Ticket_num'] == 'LINE', 'Ticket_prefix'] = 'LINE'
    X.loc[X['Ticket_num'] == 'LINE', 'Ticket_num'] = 0
    X['Ticket_num'] = X['Ticket_num'].astype(int)

    # Представляем класс каюты как категориальный признак.
    X['Pclass'] ='Pclass' + X['Pclass'].astype(str)

    # Исходные текстовые поля больше не нужны после извлечения признаков.
    X = X.drop(['Cabin','Ticket'], axis=1, errors='ignore')

    # Заполняем пропуски в категориальных столбцах отдельной категорией.
    categorical_colums = X.select_dtypes(include=['object', 'string', 'category']).columns
    for col in categorical_colums:
        X[col] = X[col].fillna(f'missing')

    return X


def get_prepared_data():
    # Загружаем обучающий набор данных по пути из конфигурации.
    data = pd.read_csv(Path(config.paths.path_to_train_data))

    # Генерация признаков
    X = engineer_features(data.drop('Survived', axis=1))
    y = data['Survived']
    
    # Разделение на выборки
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.3,
        shuffle=True,
        stratify=y,
        random_state=42
    )
    
    # Определение типов колонок
    numeric_columns = X_train.select_dtypes(include=['number']).columns
    categorical_columns = X_train.select_dtypes(include=['object', 'string']).columns
    
    # Создание препроцессора
    preprocessor = create_preprocessor(X_train, categorical_columns, numeric_columns)
    
    return X_train, X_test, y_train, y_test, preprocessor, categorical_columns

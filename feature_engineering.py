import pandas as pd
import numpy as np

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
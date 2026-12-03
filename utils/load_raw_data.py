import pandas as pd
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils.path import DATA_PATH

def load_raw_data(path=None):
    if path is None:
        path = DATA_PATH
    X_train = pd.read_csv(DATA_PATH / 'X_train.csv').values
    X_test = pd.read_csv(DATA_PATH / 'X_test.csv').values
    y_train = pd.read_csv(DATA_PATH / 'y_train.csv').values.ravel()
    y_test = pd.read_csv(DATA_PATH / 'y_test.csv').values.ravel()
    return X_train, X_test, y_train, y_test
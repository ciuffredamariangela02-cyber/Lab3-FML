from sklearn.model_selection import train_test_split
from pathlib import Path
import pandas as pd
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils.path import DATA_PATH

X = pd.read_csv(DATA_PATH / 'features.csv')
y = pd.read_csv(DATA_PATH / 'NSP.csv')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
print("train:", X_train.shape, "  test:", X_test.shape)
X_train.to_csv(DATA_PATH / 'X_train.csv', index=False)
X_test.to_csv(DATA_PATH / 'X_test.csv', index=False)
y_train.to_csv(DATA_PATH / 'y_train.csv', index=False)
y_test.to_csv(DATA_PATH / 'y_test.csv', index=False)
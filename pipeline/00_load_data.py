from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils.path import DATA_PATH

ctg = fetch_ucirepo(id=193)
data = pd.concat([ctg.data.features, ctg.data.targets["NSP"], ctg.data.targets["CLASS"]], axis=1).dropna()   # 21 features + target; 

feature_names = list(ctg.data.features.columns)
X = data[feature_names].astype(float)
y1 = data["NSP"].astype(int) - 1          # 0 = normal, 1 = suspect, 2 = pathological
y2 = data["CLASS"].astype(int) - 1   
class_names = ["normal", "suspect", "pathological"]

n, p = X.shape
print(f"X: {X.shape}  ->  n = {n} CTGs, p = {p} features")
print("CTGs per class:", dict(zip(class_names, np.bincount(y1))))

y1.to_csv(DATA_PATH / 'NSP.csv', index=False, header = True)
y2.to_csv(DATA_PATH / 'CLASS.csv', index=False, header = True)
X.to_csv(DATA_PATH / 'features.csv', index=False, header = True)
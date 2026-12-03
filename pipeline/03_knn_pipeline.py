from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils.path import DATA_PATH, FIGURE_PATH
from utils.load_raw_data import load_raw_data
from src.plot_knn import plot_scaling_regions, plot_role_of_k, accuracy
from src.knn_functions import knn_predict
from src.scaling import z_score

X_train, X_test, y_train, y_test = load_raw_data(DATA_PATH)
X_train_std, X_test_std = z_score(X_train, X_test)

ks = np.arange(1, 52, 2)
X_tr, y_tr = X_train_std[:1200], y_train[:1200]
X_val, y_val = X_train_std[1200:], y_train[1200:]
val_acc = [accuracy(y_val, knn_predict(X_tr, y_tr, X_val, k)) for k in ks]
best_k = ks[np.argmax(val_acc)]
print(f"best k on validation: {best_k} (val acc {max(val_acc):.3f})")
print(f"test accuracy with k = {best_k}: {accuracy(y_test, knn_predict(X_train_std, y_train, X_test_std, best_k)):.3f}")

feature_names = pd.read_csv(DATA_PATH / 'features.csv', nrows=0).columns.tolist()
cols = [feature_names.index("Mean"), feature_names.index("MSTV")]
X2_train, X2_test = X_train[:, cols], X_test[:, cols]
X2_train_std, X2_test_std = z_score(X2_train, X2_test)
print(f"2 features, raw:          {accuracy(y_test, knn_predict(X2_train, y_train, X2_test, 15)):.3f}")
print(f"2 features, standardised: {accuracy(y_test, knn_predict(X2_train_std, y_train, X2_test_std, 15)):.3f}")

fig = plot_scaling_regions(X2_train, X2_train_std, knn_predict, y_train)
fig.savefig(FIGURE_PATH / "knn_scaling_regions.png")

fig = plot_role_of_k(X2_train_std, X2_test_std, y_train, y_test, knn_predict)
fig.savefig(FIGURE_PATH / "knn_role_of_k.png")

# Choose k without cheating
ks = np.arange(1, 52, 2)
X_tr, y_tr = X_train_std[:1200], y_train[:1200]
X_val, y_val = X_train_std[1200:], y_train[1200:]
val_acc = [accuracy(y_val, knn_predict(X_tr, y_tr, X_val, k)) for k in ks]
best_k = ks[np.argmax(val_acc)]
print(f"best k on validation: {best_k} (val acc {max(val_acc):.3f})")
print(f"test accuracy with k = {best_k}: {accuracy(y_test, knn_predict(X_train_std, y_train, X_test_std, best_k)):.3f}")

print(f"raw features:          {accuracy(y_test, knn_predict(X_train, y_train, X_test, best_k)):.3f}")
print(f"standardised features: {accuracy(y_test, knn_predict(X_train_std, y_train, X_test_std, best_k)):.3f}")

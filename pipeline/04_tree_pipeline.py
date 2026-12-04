# Decision tree pipeline and evaluation beyond accuracy
#
# Part 1 (three classes: normal, suspect, pathological)
# 1. find the root split from scratch (src/tree_function.py) and compare it with scikit-learn;
# 2. plot a tree of depth 3 (figures/tree_depth3.png);
# 3. show overfitting: training vs test accuracy as max_depth grows (figures/tree_acc_depth.png).
#
# Part 2 (two classes: pathological yes/no)
# 4. compare a dummy "always normal" model, k-NN and a decision tree with accuracy, precision, recall, F1
#    (results/tree_results.csv) and the confusion matrix (figures/tree_confusion_matrix.png);
# 5. change the decision threshold tau and see the precision/recall trade-off (results/tree_tau_results.csv);
# 6. compare the models with ROC curves and AUC (figures/tree_knn_auc_roc.png).


from pathlib import Path
import matplotlib.pyplot as plt
import sys
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.metrics import ConfusionMatrixDisplay, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
sys.path.append(str(Path(__file__).resolve().parents[1]))

from utils.path import DATA_PATH, FIGURE_PATH, RESULTS_PATH
from utils.load_raw_data import load_raw_data
from src.tree_function import gini, best_split
from src.plot_tree import acc_depth_plot, plot_auc_roc

X_train, X_test, y_train, y_test = load_raw_data(DATA_PATH)

feature_names = pd.read_csv(DATA_PATH / 'X_train.csv').columns.tolist()

# Part 1
best_j, best_t, best_gain = None, None, -1.0
_, p = X_train.shape
for j in range(p):
    t, g = best_split(X_train[:, j], y_train, gini)
    if g > best_gain:
        best_j, best_t, best_gain = j, t, g
print(f"root split: {feature_names[best_j]} <= {best_t:.3f}   (Delta Gini = {best_gain:.4f})")

root = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X_train, y_train)
tree3 = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_train, y_train)
plt.figure(figsize=(20, 7))
class_names = ["normal", "suspect", "pathological"]
plot_tree(tree3, feature_names=feature_names, class_names=class_names, filled=True, rounded=True, fontsize=8)
plt.savefig(FIGURE_PATH / "tree_depth3.png")

fig = acc_depth_plot(X_train, y_train, X_test, y_test, depth_min = 1, depth_max = 16)
fig.savefig(FIGURE_PATH / "tree_acc_depth.png")

# Part 2
# What if we use a dummy classifier
yb_train, yb_test = (y_train == 2).astype(int), (y_test == 2).astype(int)
print(f"pathological: {yb_train.sum()} in training, {yb_test.sum()} in test")

lazy = DummyClassifier(strategy="most_frequent").fit(X_train, yb_train)
print(f"accuracy of the 'always normal' model: {accuracy_score(yb_test, lazy.predict(X_test)):.3f}")

knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).fit(X_train, yb_train)
tree = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X_train, yb_train)

ConfusionMatrixDisplay.from_predictions(yb_test, tree.predict(X_test), display_labels=["not path.", "pathological"])
plt.title("Decision tree, max_depth=4")
plt.savefig(FIGURE_PATH /'tree_confusion_matrix.png')

print(f"{'model':>14} {'accuracy':>9} {'precision':>9} {'recall':>7} {'F1':>6}")
df = []
for name, model in [("always normal", lazy), ("k-NN, k=5", knn), ("tree", tree)]:
    yp = model.predict(X_test)
    df.append({'model':name, 'accuracy': accuracy_score(yb_test, yp), 'precision': precision_score(yb_test, yp, zero_division=0), 'recall': recall_score(yb_test, yp), 'F1': f1_score(yb_test, yp)})
    print(f"{name:>14} {accuracy_score(yb_test, yp):9.3f} {precision_score(yb_test, yp, zero_division=0):9.2f} "
          f"{recall_score(yb_test, yp):7.2f} {f1_score(yb_test, yp):6.2f}")

df = pd.DataFrame(df)
df.to_csv(RESULTS_PATH / 'tree_results.csv', index = False)

df_tau = []
scores = tree.predict_proba(X_test)[:, 1]
for tau in [0.5, 0.3, 0.1]:
    yp = (scores >= tau).astype(int)
    df_tau.append({'tau':tau, 'precision':precision_score(yb_test, yp), 'recall': recall_score(yb_test, yp)})
    print(f"tau = {tau}:  precision {precision_score(yb_test, yp):.2f}   recall {recall_score(yb_test, yp):.2f}")

df_tau = pd.DataFrame(df_tau)
df_tau.to_csv(RESULTS_PATH / 'tree_tau_results.csv', index = False)
knn31 = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=31)).fit(X_train, yb_train)

models_name =[(tree, 'Decision tree'), (knn, 'k-NN, k=5'),(knn31, 'k-NN, k=31')]
fig = plot_auc_roc(models_name, X_test, yb_test)
fig.savefig(FIGURE_PATH / 'tree_knn_auc_roc.png')

print(f"k-NN, k=31:  F1 at tau = 0.5: {f1_score(yb_test, knn31.predict(X_test)):.2f}   "
      f"AUC: {roc_auc_score(yb_test, knn31.predict_proba(X_test)[:, 1]):.3f}")
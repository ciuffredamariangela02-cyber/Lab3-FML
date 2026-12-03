from sklearn.tree import DecisionTreeClassifier
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, roc_curve, roc_auc_score

def acc_depth_plot(X_train, y_train, X_test, y_test, depth_min, depth_max):
    depths = np.arange(depth_min, depth_max + 1)
    tr_acc, te_acc = [], []
    for dmax in depths:
        t = DecisionTreeClassifier(max_depth=dmax, random_state=0).fit(X_train, y_train)
        tr_acc.append(t.score(X_train, y_train))
        te_acc.append(t.score(X_test, y_test))
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(depths, tr_acc, "o-", label="training")
    ax.plot(depths, te_acc, "s-", label="test")
    ax.set(xlabel="max_depth", ylabel="accuracy")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig

def plot_auc_roc(models_name, X_test, y_test):
    fig, ax = plt.subplots(figsize=(6, 6))
    for model, name in models_name:
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k:", label="random guess")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    return fig

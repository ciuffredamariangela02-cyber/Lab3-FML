from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, validation_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils.load_raw_data import load_raw_data
from utils.path import DATA_PATH, FIGURE_PATH, RESULTS_PATH

MODELS_PATH = RESULTS_PATH / "models"
MODELS_PATH.mkdir(parents=True, exist_ok=True)

X_train, X_test, y_train, y_test = load_raw_data(DATA_PATH)
yb_train, yb_test = (y_train == 2).astype(int), (y_test == 2).astype(int)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

# 1. How reliable is one estimate? hold-out vs 5-fold CV
tree = DecisionTreeClassifier(max_depth=4, random_state=0)
f1_folds = cross_val_score(tree, X_train, yb_train, cv=cv, scoring="f1")
print("tree, F1 on each fold:", f1_folds.round(3))
print(f"tree, 5-fold CV estimate: {f1_folds.mean():.3f} ± {f1_folds.std():.3f}")

# 2. Underfitting and overfitting: validation curve of the tree
depths = np.arange(1, 16)
train_f1, val_f1 = validation_curve(DecisionTreeClassifier(random_state=0), X_train, yb_train,
                                    param_name="max_depth", param_range=depths, cv=cv, scoring="f1")
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(depths, train_f1.mean(axis=1), "o-", label="training")
ax.plot(depths, val_f1.mean(axis=1), "s-", label="validation (5-fold CV)")
ax.set(xlabel="max_depth", ylabel="F1")
ax.legend()
ax.grid(alpha=0.3)
fig.savefig(FIGURE_PATH / "tree_validation_curve.png")
plt.close(fig)

# 3. Every preprocessing x every model, chosen by cross-validation
preprocessings = {
    "none": "passthrough",
    "standard": StandardScaler(),
    "minmax": MinMaxScaler(),
}
models = {
    "knn": (KNeighborsClassifier(), {"model__n_neighbors": [1, 3, 5, 7, 9, 15, 21, 31]}),
    "tree": (DecisionTreeClassifier(random_state=0), {"model__max_depth": list(range(2, 16)) + [None]}),
    "logistic": (LogisticRegression(max_iter=5000), {"model__C": [0.01, 0.1, 1, 10, 100]}),
    "random_forest": (RandomForestClassifier(random_state=0, n_jobs=-1),
                      {"model__n_estimators": [100, 300], "model__max_depth": [None, 10]}),
    "svm": (SVC(probability=True, random_state=0), {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.1]}),
}

rows, searches = [], {}
for prep_name, prep in preprocessings.items():
    for model_name, (model, grid) in models.items():
        pipe = Pipeline([("prep", prep), ("model", model)])
        search = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=-1).fit(X_train, yb_train)
        searches[(prep_name, model_name)] = search
        rows.append({"preprocessing": prep_name, "model": model_name,
                     "best params": search.best_params_, "CV F1": round(search.best_score_, 3)})
        print(f"{prep_name:>9} + {model_name:<14} CV F1 {search.best_score_:.3f}   {search.best_params_}")

results = pd.DataFrame(rows).sort_values("CV F1", ascending=False).reset_index(drop=True)

# 4. The test set is used only now, after every choice has been made
for i, row in results.iterrows():
    best = searches[(row["preprocessing"], row["model"])].best_estimator_
    yp = best.predict(X_test)
    results.loc[i, "TEST precision"] = round(precision_score(yb_test, yp), 3)
    results.loc[i, "TEST recall"] = round(recall_score(yb_test, yp), 3)
    results.loc[i, "TEST F1"] = round(f1_score(yb_test, yp), 3)
    results.loc[i, "TEST AUC"] = round(roc_auc_score(yb_test, best.predict_proba(X_test)[:, 1]), 3)

results.to_csv(RESULTS_PATH / "model_comparison.csv", index=False)
print()
print(results.drop(columns="best params").to_string(index=False))


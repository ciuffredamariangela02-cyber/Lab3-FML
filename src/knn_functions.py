import numpy as np

def euclidean_distances(X_train, x_star):
    return np.sqrt(np.sum((X_train - x_star) ** 2, axis=1))

def knn_predict_one(X_train, y_train, x_star, k, task="classification"):
    N_star = np.argsort(euclidean_distances(X_train, x_star))[:k]
    if task == "regression":
        return y_train[N_star].mean()
    return np.bincount(y_train[N_star]).argmax()

def knn_predict(X_train, y_train, X_new, k, task="classification"):
    return np.array([knn_predict_one(X_train, y_train, x, k, task) for x in X_new])

def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)
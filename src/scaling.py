import numpy as np

def z_score(X_train, X_test):
    mean = np.mean(X_train, axis = 0)
    std = np.std(X_train, axis = 0)
    X_train_scaled = (X_train - mean) /std
    X_test_scaled = (X_test - mean) /std
    return X_train_scaled, X_test_scaled
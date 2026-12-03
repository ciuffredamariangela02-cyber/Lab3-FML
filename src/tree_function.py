import numpy as np

def gini(y):
    _, counts = np.unique(y, return_counts=True)
    prop = counts / len(y)
    return 1 - np.sum(prop ** 2)

def entropy(y):
    _, counts = np.unique(y, return_counts=True)
    prop = counts / len(y)
    return -np.sum(prop * np.log2(prop))

def split_gain(x, y, t, impurity):
    left = x <= t
    return impurity(y) - (left.mean() * impurity(y[left]) + (~left).mean() * impurity(y[~left]))

def best_split(x, y, impurity):
    values = np.unique(x)
    thresholds = (values[:-1] + values[1:]) / 2
    gains = np.array([split_gain(x, y, t, impurity) for t in thresholds])
    return thresholds[np.argmax(gains)], gains.max()
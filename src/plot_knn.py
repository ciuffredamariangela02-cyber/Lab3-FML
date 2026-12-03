import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from src.knn_functions import accuracy

CMAP_BOLD = ListedColormap(["tab:green", "tab:orange", "tab:red"])
CMAP_LIGHT = ListedColormap(["#a3e396", "#fdd0a2", "#fcbba1"])

def plot_regions(predict, X2, y, ax=None, title="", xlabel="", ylabel="", steps=150):
    ax = ax or plt.gca()
    pad = 0.05 * (X2.max(axis=0) - X2.min(axis=0))
    g0 = np.linspace(X2[:, 0].min() - pad[0], X2[:, 0].max() + pad[0], steps)
    g1 = np.linspace(X2[:, 1].min() - pad[1], X2[:, 1].max() + pad[1], steps)
    G0, G1 = np.meshgrid(g0, g1)
    Z = predict(np.column_stack([G0.ravel(), G1.ravel()])).reshape(G0.shape)
    ax.pcolormesh(G0, G1, Z, cmap=CMAP_LIGHT, vmin=0, vmax=2, shading="auto")
    ax.scatter(X2[:, 0], X2[:, 1], c=y, cmap=CMAP_BOLD, vmin=0, vmax=2, s=10, edgecolor="k", linewidth=0.2)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)


def plot_scaling_regions(X2_train, X2_train_std, knn_predict, y_train, k=15):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    plot_regions(lambda P: knn_predict(X2_train, y_train, P, k), X2_train, y_train, axes[0],
                 f"k = {k}, raw features", "Mean [bpm]", "MSTV")
    plot_regions(lambda P: knn_predict(X2_train_std, y_train, P, k), X2_train_std, y_train, axes[1],
                 f"k = {k}, standardised", "scaled Mean", "scaled MSTV")
    return fig


def plot_role_of_k(X2_train_std, X2_test_std, y_train, y_test, knn_predict, ks=(1, 15, 301)):
    fig, axes = plt.subplots(1, len(ks), figsize=(16, 4.5))
    for ax, k in zip(axes, ks):
        acc_tr = accuracy(y_train, knn_predict(X2_train_std, y_train, X2_train_std, k))
        acc_te = accuracy(y_test, knn_predict(X2_train_std, y_train, X2_test_std, k))
        plot_regions(lambda P: knn_predict(X2_train_std, y_train, P, k), X2_train_std, y_train, ax,
                     f"k = {k}: train {acc_tr:.2f}, test {acc_te:.2f}", "scaled Mean", "scaled MSTV")
    return fig
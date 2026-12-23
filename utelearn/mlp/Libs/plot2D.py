import numpy as np
import matplotlib.pyplot as plt


def plot_2d(datasets, save_path=None):
    n = len(datasets)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5))
    if n == 1:
        axes = [axes]

    markers = ['o', 's', '^', 'D', 'v', 'x', '+']

    for ax, item in zip(axes, datasets):
        title = item[0]
        P = np.asarray(item[1])
        L = item[2] if len(item) > 2 else None

        if L is None:
            # Dữ liệu chưa phân lớp: vẽ cùng một màu đen, không chú thích lớp
            ax.scatter(P[:, 0], P[:, 1], color='black', marker='o', s=20)
        else:
            L = np.asarray(L)
            if L.ndim == 2:
                L = np.argmax(L, axis=1) if L.shape[1] > 1 else L.ravel()

            for c in np.unique(L):
                idx = (L == c)
                ax.scatter(
                    P[idx, 0],
                    P[idx, 1],
                    marker=markers[int(c) % len(markers)],
                    s=20,
                    label=f'Class {int(c)}'
                )
            ax.legend()

        ax.set_title(title)
        ax.set_xlabel('$x_1$')
        ax.set_ylabel('$x_2$')
        ax.grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_regression(X, y_true, y_pred=None, title="Regression", save_path=None):
    X = np.asarray(X).ravel()
    y_true = np.asarray(y_true).ravel()
    order = np.argsort(X)

    plt.figure(figsize=(6, 4.5))
    plt.scatter(X, y_true, color='lightcoral', s=20, label='Data')

    if y_pred is not None:
        y_pred = np.asarray(y_pred).ravel()
        plt.plot(X[order], y_pred[order], color='black', linewidth=2, label='Prediction')

    plt.title(title)
    plt.xlabel('$x$')
    plt.ylabel('$y$')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

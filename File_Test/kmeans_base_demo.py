"""
K-Means Lib

Thuật toán chia N mẫu thành k cụm bằng cách lặp:
1. Gán mỗi điểm vào tâm cụm gần nhất.
2. Dời mỗi tâm cụm về trung bình các điểm trong cụm đó.
Lặp đến khi tâm cụm không còn di chuyển đáng kể.
"""

import numpy as np


class KMeans:
    """
    Phân cụm K-Means.

    Parameters
    ----------
    k : int, default=2
        Số cụm cần chia.
    max_iters : int, default=100
        Số vòng lặp tối đa.
    tol : float, default=1e-4
        Dừng sớm nếu mọi tâm cụm di chuyển ít hơn giá trị này.
    random_state : int or None, default=42
        Seed để khởi tạo tâm cụm. Cùng seed thì cùng kết quả.
        Đặt None nếu muốn kết quả khác nhau mỗi lần chạy.

    Attributes
    ----------
    centroids : ndarray, shape (k, n_features)
        Tọa độ các tâm cụm sau khi huấn luyện.
    labels : ndarray, shape (n_samples,)
        Nhãn cụm của từng mẫu trong tập huấn luyện.
    inertia_ : float
        Tổng bình phương khoảng cách từ các mẫu đến tâm cụm gần nhất.
    n_iter_ : int
        Số vòng lặp đã thực hiện.
    """

    def __init__(self, k=2, max_iters=100, tol=1e-4, random_state=42):
        if k <= 0:
            raise ValueError(f"k phải là số nguyên dương, nhận được: {k}")
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.random_state = random_state

        self.centroids = None
        self.labels = None
        self.inertia_ = None
        self.n_iter_ = 0

    def fit(self, X):
        """Huấn luyện mô hình trên dữ liệu X (shape: n_samples, n_features)."""
        X = np.asarray(X, dtype=float)

        # Dùng RandomState riêng để không làm thay đổi seed toàn cục của numpy
        rng = np.random.RandomState(self.random_state)
        indices = rng.permutation(X.shape[0])[: self.k]
        self.centroids = X[indices].copy()

        for i in range(self.max_iters):
            self.n_iter_ = i + 1
            self.labels = self._assign_clusters(X)           # Bước 1: gán cụm
            new_centroids = self._update_centroids(X)        # Bước 2: cập nhật tâm

            shift = np.linalg.norm(new_centroids - self.centroids, axis=1)
            self.centroids = new_centroids
            if np.all(shift < self.tol):                     # Bước 3: kiểm tra hội tụ
                break

        self.inertia_ = self.inertia(X)
        return self

    def predict(self, X):
        """Trả về nhãn cụm gần nhất cho các mẫu trong X."""
        if self.centroids is None:
            raise RuntimeError("Hãy gọi fit(X) trước khi predict.")
        return self._assign_clusters(np.asarray(X, dtype=float))

    def fit_predict(self, X):
        """Huấn luyện và trả về nhãn cụm của X."""
        return self.fit(X).labels

    def inertia(self, X):
        """Tổng bình phương khoảng cách từ mỗi mẫu đến tâm cụm của nó."""
        X = np.asarray(X, dtype=float)
        labels = self._assign_clusters(X)
        return float(np.sum((X - self.centroids[labels]) ** 2))

    def _assign_clusters(self, X):
        """Khoảng cách Euclid từ mỗi điểm đến mỗi tâm, lấy tâm gần nhất."""
        distances = np.linalg.norm(X[:, np.newaxis, :] - self.centroids, axis=2)
        return np.argmin(distances, axis=1)

    def _update_centroids(self, X):
        """Tâm mới = trung bình các điểm trong cụm. Cụm rỗng thì giữ tâm cũ."""
        new_centroids = self.centroids.copy()
        for i in range(self.k):
            points = X[self.labels == i]
            if len(points) > 0:
                new_centroids[i] = points.mean(axis=0)
        return new_centroids

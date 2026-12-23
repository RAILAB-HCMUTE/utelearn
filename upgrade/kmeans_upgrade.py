"""
K-Means Clustering Library
======================================================
Partitions N samples into K clusters using an iterative 3-step process:
  Step 1: Assign each data point to its closest centroid.
  Step 2: Recalculate centroids as the mean of points in each cluster.
  Step 3: Check convergence (stop when centroids move less than tolerance).
"""

import numpy as np


class KMeans:
    """
    K-Means Clustering.

    Parameters
    ----------
    k : int, default=2
        Number of clusters to form. Must be a positive integer.
    max_iters : int, default=100
        Maximum number of iterations.
    tol : float, default=1e-4
        Convergence tolerance. Stops early if coordinate changes are less than tol.
    random_state : int or None, default=42
        Seed for centroid initialization. Set to None for random behavior.

    Attributes
    ----------
    centroids : ndarray of shape (k, n_features)
        Coordinates of cluster centers after fitting.
    labels : ndarray of shape (n_samples,)
        Cluster labels assigned to each training sample.
    inertia_ : float
        Sum of squared distances of samples to their closest cluster center.
    n_iter_ : int
        Number of iterations performed.
    """

    def __init__(self, k=2, max_iters=100, tol=1e-4, random_state=42):
        if k <= 0:
            raise ValueError(f"`k` must be a positive integer, got: {k}")
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.random_state = random_state

        self.centroids = None
        self.labels = None
        self.inertia_ = None
        self.n_iter_ = 0

    def fit(self, X):
        """Fit the K-Means model to input data X (shape: n_samples, n_features)."""
        X = np.asarray(X, dtype=float)
        if len(X) < self.k:
            raise ValueError(f"Number of samples ({len(X)}) must be >= k ({self.k})")

        # Step 0: Randomly select k initial centroids without altering global numpy seed
        rng = np.random.RandomState(self.random_state)
        random_indices = rng.permutation(X.shape[0])[: self.k]
        self.centroids = X[random_indices].copy()

        for i in range(self.max_iters):
            self.n_iter_ = i + 1

            # Step 1: Assign points to the closest cluster
            self.labels = self._assign_clusters(X)

            # Step 2: Calculate new centroid positions
            new_centroids = self._calculate_centroids(X)

            # Step 3: Check stopping condition (coordinate-wise absolute change < tol)
            if np.all(np.abs(new_centroids - self.centroids) < self.tol):
                self.centroids = new_centroids
                break

            self.centroids = new_centroids

        # Compute inertia (Within-Cluster Sum of Squares) after convergence
        self.inertia_ = self.inertia(X)
        return self

    def predict(self, X):
        """Predict the closest cluster label for each sample in X."""
        if self.centroids is None:
            raise RuntimeError("The model is not fitted yet. Please call `fit(X)` before `predict(X)`.")
        return self._assign_clusters(np.asarray(X, dtype=float))

    def fit_predict(self, X):
        """Fit the model and predict cluster labels for X."""
        return self.fit(X).labels

    def inertia(self, X):
        """Calculate inertia: sum of squared distances to closest cluster center."""
        X = np.asarray(X, dtype=float)
        labels = self._assign_clusters(X)
        return float(np.sum((X - self.centroids[labels]) ** 2))

    def _assign_clusters(self, X):
        """Compute Euclidean distance to each centroid and select the closest one."""
        distances = np.linalg.norm(X[:, np.newaxis] - self.centroids, axis=2)
        return np.argmin(distances, axis=1)

    def _calculate_centroids(self, X):
        """Calculate new centroids by taking the mean of each cluster's points."""
        new_centroids = []
        for i in range(self.k):
            cluster_points = X[self.labels == i]
            if len(cluster_points) == 0:
                # Handle empty cluster: preserve previous centroid
                new_centroids.append(self.centroids[i])
            else:
                new_centroids.append(cluster_points.mean(axis=0))
        return np.array(new_centroids)

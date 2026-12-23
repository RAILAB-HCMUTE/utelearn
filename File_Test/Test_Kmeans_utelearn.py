import numpy as np
import matplotlib.pyplot as plt
from utelearn.kmeans import kmeans as km
from utelearn.points import points as point

# 1. Initialize 3 zone point datasets (n_points=1000 points per zone, n_classes=3, n_dimensions=2)
zone_data = point.Zone(n_points=1000, n_classes=3, n_dimensions=2)
X = zone_data.P  # Data matrix of sample points
y_true = zone_data.L  # Ground truth labels

# 2. Initialize and train the K-Means model with k = 3 (matching the 3 zones)
kmeans = km.KMeans(k=3, max_iters=100)
kmeans.fit(X)

# 3. Predict cluster labels for the data points
labels = kmeans.predict(X)

# 4. Print the coordinates of the obtained cluster centroids
print("Coordinates of the Centroids:")
print(kmeans.centroids)

# 5. Visualize the clustering results using a scatter plot
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', marker='o', alpha=0.7, edgecolors='k', label='Zone Data Points')
plt.scatter(kmeans.centroids[:, 0], kmeans.centroids[:, 1], c='red', marker='X', s=250, edgecolors='k', label='Centroids')

plt.title("K-Means Clustering on 3 Zones", fontsize=14)
plt.xlabel("X Axis", fontsize=12)
plt.ylabel("Y Axis", fontsize=12)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()
import numpy as np
import matplotlib.pyplot as plt
from utelearn.kmeans import KMeans

# 1. Tạo dữ liệu mẫu: 3 đám mây điểm, mỗi đám 100 điểm (Tổng cộng 300 điểm)
np.random.seed(42)
cluster1 = np.random.randn(100, 2) + np.array([2, 6])
cluster2 = np.random.randn(100, 2) + np.array([-4, -2])
cluster3 = np.random.randn(100, 2) + np.array([5, -3])

X = np.vstack([cluster1, cluster2, cluster3])

# 2. Khởi tạo và huấn luyện mô hình K-Means với k = 3
k = 3
kmeans = KMeans(k=k, max_iters=100)
kmeans.fit(X)

# 3. Lấy tọa độ các tâm cụm (centroids) và gán nhãn cho từng điểm dữ liệu
centroids = kmeans.centroids
print("Tọa độ 3 tâm cụm (Centroids):")
print(centroids)

# Gán nhãn dựa vào khoảng cách gần nhất tới các centroids
labels = np.argmin([np.linalg.norm(X - c, axis=1) for c in centroids], axis=0)

# 4. Trực quan hóa kết quả
plt.figure(figsize=(9, 7))
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='Set1', marker='o', alpha=0.7, edgecolors='k', label='Điểm dữ liệu')
plt.scatter(centroids[:, 0], centroids[:, 1], c='black', marker='X', s=300, edgecolors='white', linewidth=2, label='Tâm cụm (Centroids)')

plt.title(f"Phân cụm K-Means với k={k} (utelearn)", fontsize=14, fontweight='bold')
plt.xlabel("Trục X", fontsize=12)
plt.ylabel("Trục Y", fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()
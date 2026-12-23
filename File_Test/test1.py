import numpy as np
from utelearn import KMeans

# Tạo dữ liệu giả lập ngẫu nhiên
X = np.random.rand(100, 2)

# Khởi tạo và chạy thuật toán K-Means từ thư viện utelearn
model = KMeans(k=3)
model.fit(X)

print("Cài đặt thành công! Tọa độ các tâm cụm (Centroids):")
print(model.centroids)
print("Nhãn phân cụm của các điểm dữ liệu (Labels):")
print(model.labels[:10]) # In ra 10 nhãn đầu tiên
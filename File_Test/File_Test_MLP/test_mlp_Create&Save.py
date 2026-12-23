import numpy as np
from utelearn.points import points as point

# Import các thành phần theo cấu trúc module utelearn.mlp hiện tại
from utelearn.mlp import model, layer, activation, loss, optimizer, accuracy, plot2D

# 1. Khởi tạo dữ liệu huấn luyện và kiểm định bằng lớp Spiral
n_points = 1000
Training_Data = point.Spiral(n_points, 3, 2)
Validation_Data = point.Spiral(n_points, 3, 2)

# 2. Xây dựng kiến trúc mạng nơ-ron
my_model = model.Model()

my_model.add(layer.Dense_Regularization(2, 128, l1_W=0.00001, l2_W=0.00001))
my_model.add(activation.ReLU())
my_model.add(layer.Dense_Dropout(0.01))
my_model.add(layer.Dense_Regularization(128, 64, l1_W=0.00001, l2_W=0.00001))
my_model.add(activation.ReLU())
my_model.add(layer.Dense(64, 3))
my_model.add(activation.Linear())

# 3. Cấu hình hàm mất mát, bộ tối ưu và độ đo
my_model.compile(
    loss=activation.Softmax_Loss_CCE(),
    optimizer=optimizer.Adam(learning_rate=0.002, decay=1e-5, beta1=0.9, beta2=0.99),
    metric=accuracy.ClassificationAccuracy()
)

# 4. Huấn luyện mô hình theo mini-batch
my_model.fit(
    Training_Data.P,
    Training_Data.L,
    val_data=(Validation_Data.P, Validation_Data.L),
    epochs=500,
    batch_size=32
)

# 5. Dự đoán và trực quan hóa kết quả bằng plot2D
output = my_model.predict(Training_Data.P)
predictions = np.argmax(output, axis=1)

plot2D.plot_2d([
    ("Training data", Training_Data.P, Training_Data.L),
    ("Training Result", Training_Data.P, predictions)
])

# 6. Lưu tham số mô hình (.npz)
print("Saving model ...")
my_model.save_parameters('spiral_mlp.npz')
print("Model saved successfully!")

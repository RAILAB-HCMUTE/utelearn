import numpy as np
from utelearn.points import points as point

# Import các thành phần theo cấu trúc module utelearn.mlp hiện tại
from utelearn.mlp import model, layer, activation, loss, optimizer, accuracy, plot2D

# 1. Khởi tạo tập dữ liệu kiểm thử mới bằng lớp Spiral
n_points = 1000
Test_Data = point.Spiral(n_points, 3, 2)

# 2. Tái tạo đúng kiến trúc mạng đã huấn luyện
my_model = model.Model()

my_model.add(layer.Dense(2, 128))
my_model.add(activation.ReLU())
my_model.add(layer.Dense_Dropout(0.01))
my_model.add(layer.Dense(128, 64))
my_model.add(activation.ReLU())
my_model.add(layer.Dense(64, 3))
my_model.add(activation.Linear())

# 3. Cấu hình hàm mất mát, bộ tối ưu và độ đo
my_model.compile(
    loss=activation.Softmax_Loss_CCE(),
    optimizer=optimizer.Adam(),
    metric=accuracy.ClassificationAccuracy()
)

# 4. Nạp tham số mô hình từ file spiral_mlp.npz
print("Loading model parameters ...")
my_model.load_parameters('spiral_mlp.npz')
print("Model loaded successfully!")

# 5. Dự đoán trên tập dữ liệu kiểm thử mới
output = my_model.predict(Test_Data.P)
predictions = np.argmax(output, axis=1)

# 6. Trực quan hóa nhãn thật và kết quả dự đoán cạnh nhau bằng plot2D
plot2D.plot_2d([
    ("Ground Truth Test Data", Test_Data.P, Test_Data.L),
    ("Model Prediction Results", Test_Data.P, predictions)
])

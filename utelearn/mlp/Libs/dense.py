import numpy as np

class Dense:
    def __init__(self, n_inputs, n_neurons, scale=0.01):
        # Khởi tạo trọng số ngẫu nhiên nhỏ và bias bằng 0
        self.W = np.random.randn(n_inputs, n_neurons) * scale
        self.b = np.zeros(n_neurons)

    def forward(self, x):
        # Lưu lại ngõ vào để dùng cho bước lan truyền ngược
        self.x = x
        self.output = x @ self.W + self.b
        return self.output

    def backward(self, grad_out):
        # Đạo hàm theo trọng số và bias
        self.dW = self.x.T @ grad_out
        self.db = np.sum(grad_out, axis=0)

        # Đạo hàm truyền ngược về ngõ vào
        self.dx = grad_out @ self.W.T
        return self.dx

class Dense_Dropout:
    def __init__(self, rate=0.1):
        if not (0.0 <= rate < 1.0):
            raise ValueError("rate phải nằm trong khoảng [0, 1)")
        # Xác suất giữ lại nơ-ron
        self.keep_prob = 1.0 - rate

    def forward(self, x, training=True):
        x = np.asarray(x)
        # Khi suy luận/đánh giá thì giữ nguyên ngõ vào, không dropout
        if not training:
            self.mask = np.ones_like(x, dtype=float)
            self.output = x.copy()
            return self.output

        self.mask = (np.random.random(x.shape) < self.keep_prob) / self.keep_prob
        self.output = x * self.mask
        return self.output

    def backward(self, grad_out):
        self.dx = grad_out * self.mask
        return self.dx

class Dense_Regularization:
    def __init__(self, n_inputs, n_neurons, scale=0.01,
                 l1_W=0.0, l2_W=0.0, l1_b=0.0, l2_b=0.0):
        # Khởi tạo trọng số ngẫu nhiên nhỏ và bias bằng 0
        self.W = np.random.randn(n_inputs, n_neurons) * scale
        self.b = np.zeros(n_neurons)

        # Hệ số điều chuẩn L1, L2 cho trọng số và bias
        self.l1_W = l1_W
        self.l2_W = l2_W
        self.l1_b = l1_b
        self.l2_b = l2_b

    def forward(self, x):
        # Lưu lại ngõ vào để dùng cho bước lan truyền ngược
        self.x = x
        self.output = x @ self.W + self.b
        return self.output

    def backward(self, grad_out):
        # Đạo hàm theo trọng số và bias
        self.dW = self.x.T @ grad_out
        self.db = np.sum(grad_out, axis=0)

        # Cộng thêm đạo hàm điều chuẩn L1, L2 cho trọng số
        if self.l1_W > 0:
            self.dW += self.l1_W * np.sign(self.W)
        if self.l2_W > 0:
            self.dW += 2 * self.l2_W * self.W

        # Cộng thêm đạo hàm điều chuẩn L1, L2 cho bias
        if self.l1_b > 0:
            self.db += self.l1_b * np.sign(self.b)
        if self.l2_b > 0:
            self.db += 2 * self.l2_b * self.b

        # Đạo hàm truyền ngược về ngõ vào
        self.dx = grad_out @ self.W.T
        return self.dx

    def reg_loss(self):
        # Tính giá trị mất mát điều chuẩn của tầng này
        loss = 0.0
        if self.l1_W > 0:
            loss += self.l1_W * np.sum(np.abs(self.W))
        if self.l2_W > 0:
            loss += self.l2_W * np.sum(self.W ** 2)
        if self.l1_b > 0:
            loss += self.l1_b * np.sum(np.abs(self.b))
        if self.l2_b > 0:
            loss += self.l2_b * np.sum(self.b ** 2)
        return loss

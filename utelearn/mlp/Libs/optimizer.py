import numpy as np

class SGD:
    def __init__(self, learning_rate=1.0):
        self.learning_rate = learning_rate

    def update(self, layer):
        layer.W -= self.learning_rate * layer.dW
        layer.b -= self.learning_rate * layer.db

class SGD_decay_momentum:
    def __init__(self, learning_rate=1.0, decay=0.0, momentum=0.0):
        self.learning_rate = learning_rate
        self.current_lr = learning_rate
        self.decay = decay
        self.momentum = momentum
        self.step = 0
        self.vW = {}  # Lưu vận tốc trọng số cho từng tầng
        self.vb = {}  # Lưu vận tốc độ chệch cho từng tầng

    def update(self, layer):
        if self.momentum > 0:
            # Khởi tạo vận tốc bằng 0 ở lần cập nhật đầu tiên của tầng này
            if layer not in self.vW:
                self.vW[layer] = np.zeros_like(layer.W)
                self.vb[layer] = np.zeros_like(layer.b)

            # Cập nhật vận tốc và tham số
            self.vW[layer] = self.momentum * self.vW[layer] + layer.dW
            self.vb[layer] = self.momentum * self.vb[layer] + layer.db

            layer.W -= self.current_lr * self.vW[layer]
            layer.b -= self.current_lr * self.vb[layer]
        else:
            layer.W -= self.current_lr * layer.dW
            layer.b -= self.current_lr * layer.db

    def next_step(self):
        # Gọi 1 lần sau khi đã cập nhật xong các tầng
        self.step += 1
        if self.decay > 0:
            self.current_lr = self.learning_rate / (1.0 + self.decay * self.step)

class RMSProp:
    def __init__(self, learning_rate=0.001, decay=0.0, epsilon=1e-7, rho=0.9):
        self.learning_rate = learning_rate
        self.current_lr = learning_rate
        self.decay = decay
        self.epsilon = epsilon
        self.rho = rho
        self.step = 0
        self.sW = {}  
        self.sb = {}  

    def update(self, layer):
        # Khởi tạo bộ đệm bằng 0 ở lần cập nhật đầu tiên của tầng này
        if layer not in self.sW:
            self.sW[layer] = np.zeros_like(layer.W)
            self.sb[layer] = np.zeros_like(layer.b)

        # Cập nhật trung bình trượt bình phương gradient
        self.sW[layer] = self.rho * self.sW[layer] + (1.0 - self.rho) * (layer.dW ** 2)
        self.sb[layer] = self.rho * self.sb[layer] + (1.0 - self.rho) * (layer.db ** 2)

        # Cập nhật trọng số và độ chệch
        layer.W -= self.current_lr * layer.dW / (np.sqrt(self.sW[layer]) + self.epsilon)
        layer.b -= self.current_lr * layer.db / (np.sqrt(self.sb[layer]) + self.epsilon)

    def next_step(self):
        # Gọi 1 lần sau khi đã cập nhật xong các tầng
        self.step += 1
        if self.decay > 0:
            self.current_lr = self.learning_rate / (1.0 + self.decay * self.step)

class Adam:
    def __init__(self, learning_rate=0.001, decay=0.0, epsilon=1e-7, beta1=0.9, beta2=0.999):
        self.learning_rate = learning_rate
        self.current_lr = learning_rate
        self.decay = decay
        self.epsilon = epsilon
        self.beta1 = beta1
        self.beta2 = beta2
        self.step = 0
        self.mW = {}  # Mô-men bậc 1 (động lượng) của W
        self.mb = {}  # Mô-men bậc 1 (động lượng) của b
        self.vW = {}  # Mô-men bậc 2 (bình phương gradient) của W
        self.vb = {}  # Mô-men bậc 2 (bình phương gradient) của b

    def update(self, layer):
        # Khởi tạo bộ đệm bằng 0 ở lần cập nhật đầu tiên của tầng này
        if layer not in self.mW:
            self.mW[layer] = np.zeros_like(layer.W)
            self.mb[layer] = np.zeros_like(layer.b)
            self.vW[layer] = np.zeros_like(layer.W)
            self.vb[layer] = np.zeros_like(layer.b)

        t = self.step + 1  # Đếm từ 1 để tránh chia cho 0 khi hiệu chỉnh độ chệch khởi tạo

        # Cập nhật mô-men bậc 1 và hiệu chỉnh độ chệch khởi tạo
        self.mW[layer] = self.beta1 * self.mW[layer] + (1.0 - self.beta1) * layer.dW
        self.mb[layer] = self.beta1 * self.mb[layer] + (1.0 - self.beta1) * layer.db
        mW_hat = self.mW[layer] / (1.0 - self.beta1 ** t)
        mb_hat = self.mb[layer] / (1.0 - self.beta1 ** t)

        # Cập nhật mô-men bậc 2 và hiệu chỉnh độ chệch khởi tạo
        self.vW[layer] = self.beta2 * self.vW[layer] + (1.0 - self.beta2) * (layer.dW ** 2)
        self.vb[layer] = self.beta2 * self.vb[layer] + (1.0 - self.beta2) * (layer.db ** 2)
        vW_hat = self.vW[layer] / (1.0 - self.beta2 ** t)
        vb_hat = self.vb[layer] / (1.0 - self.beta2 ** t)

        # Cập nhật trọng số và độ chệch
        layer.W -= self.current_lr * mW_hat / (np.sqrt(vW_hat) + self.epsilon)
        layer.b -= self.current_lr * mb_hat / (np.sqrt(vb_hat) + self.epsilon)

    def next_step(self):
        # Gọi 1 lần sau khi đã cập nhật xong các tầng
        self.step += 1
        if self.decay > 0:
            self.current_lr = self.learning_rate / (1.0 + self.decay * self.step)
import sys
import os

# Import module cnn from utelearn
from utelearn import cnn as cnn

# Set data path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(BASE_DIR, 'data', 'data_Process')

# 1. Load dataset
class_names = cnn.dataset.get_class_names(dataset_path)
num_classes = len(class_names)

print("Initializing raw image dataset loading sequence (Target resolution: 128x128)...")
X, y, X_test, y_test = cnn.dataset.create_data_ImageRGB(dataset_path)
print("Dataset Loaded !")
print(f"Loaded folder names (Flowers): {class_names} (Total classes: {num_classes})")

# 2. Date preprocess (Change tensor norm & normalize pixel)
# Change from (Batch, H, W, Channel) to (Batch, Channel, H, W)
X = cnn.np.transpose(X, (0, 3, 1, 2))
X_test = cnn.np.transpose(X_test, (0, 3, 1, 2))

# Normalize pixels to [-1, 1]
X = (X.astype(cnn.np.float32) / 255.0 - 0.5) * 2
X_test = (X_test.astype(cnn.np.float32) / 255.0 - 0.5) * 2

# 3. Data Shuffling
keys = cnn.np.array(range(X.shape[0]))
cnn.np.random.shuffle(keys)
X = X[keys]
y = y[keys]
print("X training tensor shape:", X.shape)
print("y training label shape:", y.shape)

keys = cnn.np.array(range(X_test.shape[0]))
cnn.np.random.shuffle(keys)
X_test = X_test[keys]
y_test = y_test[keys]

# 4. Build CNN Model
model = cnn.model.Model()

# Layer 1
model.add(cnn.convolution.Layer_Convolution(n_filters=16, filter_size=3, channels=3, stride=1, padding=1))
model.add(cnn.convolution.Layer_BatchNormalization(channels=16))
model.add(cnn.activation.Activation_ReLU())
model.add(cnn.convolution.Layer_MaxPooling(pool_size=2, stride=2))

# Layer 2
model.add(cnn.convolution.Layer_Convolution(n_filters=32, filter_size=3, channels=16, stride=1, padding=1))
model.add(cnn.convolution.Layer_BatchNormalization(channels=32))
model.add(cnn.activation.Activation_ReLU())
model.add(cnn.convolution.Layer_MaxPooling(pool_size=2, stride=2))

# Layer 3
model.add(cnn.convolution.Layer_Convolution(n_filters=64, filter_size=3, channels=32, stride=1, padding=1))
model.add(cnn.convolution.Layer_BatchNormalization(channels=64))
model.add(cnn.activation.Activation_ReLU())
model.add(cnn.convolution.Layer_MaxPooling(pool_size=2, stride=2))

# Layer 4
model.add(cnn.convolution.Layer_Convolution(n_filters=128, filter_size=3, channels=64, stride=1, padding=1))
model.add(cnn.convolution.Layer_BatchNormalization(channels=128))
model.add(cnn.activation.Activation_ReLU())
model.add(cnn.convolution.Layer_MaxPooling(pool_size=2, stride=2))

# Layer 5
model.add(cnn.convolution.Layer_Convolution(n_filters=128, filter_size=3, channels=128, stride=1, padding=1))
model.add(cnn.convolution.Layer_BatchNormalization(channels=128))
model.add(cnn.activation.Activation_ReLU())
model.add(cnn.convolution.Layer_MaxPooling(pool_size=2, stride=2))

# Flatten & Dense Layers
model.add(cnn.convolution.Layer_Flatten())

model.add(cnn.layer.Dense_Dropout(0.4))
model.add(cnn.layer.Layer_Dense_Regularization(2048, 256, weights_regularizer_l2=1e-2))
model.add(cnn.activation.Activation_ReLU())
model.add(cnn.layer.Dense_Dropout(0.5))
model.add(cnn.layer.Layer_Dense_Regularization(256, num_classes))
model.add(cnn.activation.Activation_Linear())

# 5. Set Loss, Optimizer và Accuracy
model.set(
    loss=cnn.activation.Activation_Softmax_Loss_CategoricalCrossEntropy(),
    optimizer=cnn.optimizer.Optimizer_Adam(learning_rate=0.0005, decay=5e-6, epsilon=1e-7, beta1=0.9, beta2=0.999),
    accuracy=cnn.accuracy.Accuracy_Categorical()
)
model.finalize()

# 6. Train model
validation_data_P = X_test
validation_data_L = y_test

print("\nNOW START TRAINING ...\n")
model.train(X, y, validation_data_P, validation_data_L, epochs=5, batch_size=64, print_every=100, patience=15)

# 7. Save model
parameters = model.get_parameters()
print("Serializing optimized model parameters ...")
save_path = os.path.join(BASE_DIR, 'Model_.parms')
model.save_parameters(save_path)
print(f"Model saved safely to {save_path} !")
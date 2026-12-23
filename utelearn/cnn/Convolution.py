try:
    import cupy as np
    # Initialize cuBLAS during startup to prematurely identify and intercept potential Windows DLL lazy-loading anomalies.
    _ = np.tensordot(np.ones((2, 2)), np.ones((2, 2)), axes=1)
except Exception as e:
    import warnings
    warnings.warn(f"CuPy failed to load GPU core library (cuBLAS): {e}\n=> Automatically switched to NumPy (CPU). Please install 'cupy-cuda12x' to fix this.")
    import numpy as np
import cv2

class Convolution:
    def __init__(self, kernel, stride=1, padding=0, pool_size=2, pool_stride=2):
        self.kernel = kernel
        self.stride = stride
        self.padding = padding
        self.pool_size = pool_size
        self.pool_stride = pool_stride

    def resize(self, image, new_height, new_width):
    
        old_height, old_width = image.shape
        resized = np.zeros((new_height, new_width), dtype=image.dtype)

        row_scale = old_height / new_height
        col_scale = old_width / new_width

        for i in range(new_height):
            for j in range(new_width):
                src_x = min(int(i * row_scale), old_height - 1)
                src_y = min(int(j * col_scale), old_width - 1)
                resized[i, j] = image[src_x, src_y]

        return resized

    def conv2d(self, input):
        input = np.asarray(input)
        kernel = np.asarray(self.kernel)
        kH, kW = kernel.shape
        if self.padding > 0:
            input = np.pad(input, ((self.padding, self.padding), (self.padding, self.padding)), mode='constant')

        H_in, W_in = input.shape
        H_out = (H_in - kH) // self.stride + 1
        W_out = (W_in - kW) // self.stride + 1

        shape = (H_out, W_out, kH, kW)
        strides = (input.strides[0]*self.stride, input.strides[1]*self.stride, input.strides[0], input.strides[1])
        windows = np.lib.stride_tricks.as_strided(input, shape=shape, strides=strides)
        output = np.tensordot(windows, kernel, axes=((2, 3), (0, 1)))

        return output

    def max_pool2d(self, input):
        input = np.asarray(input)
        H_in, W_in = input.shape
        pool_size = self.pool_size
        stride = self.pool_stride

        H_out = (H_in - pool_size) // stride + 1
        W_out = (W_in - pool_size) // stride + 1

        shape = (H_out, W_out, pool_size, pool_size)
        strides = (input.strides[0]*stride, input.strides[1]*stride, input.strides[0], input.strides[1])
        windows = np.lib.stride_tricks.as_strided(input, shape=shape, strides=strides)
        output = np.max(windows, axis=(2, 3))

        return output

    def forward(self, input):
        conv_output = self.conv2d(input)
        pooled_output = self.max_pool2d(conv_output)
        return conv_output, pooled_output

# 1. Foundational spatial convolution kernels (3x3)
basic_kernels = [
    np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]]),       # Vertical edge gradient extraction
    np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]]),       # Horizontal edge gradient extraction
    np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]]) / 9.0,    # Spatial low-pass filter for chromatic smoothing
    np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]),      # High-pass filter for edge sharpening
    np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]]),       # 45-degree directional gradient extraction
    np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]])        # 135-degree directional gradient extraction
]

# 2. Generation function for parameterized Gabor filters
def create_gabor_kernel(ksize, sigma, theta, lamda, gamma):
    half = ksize // 2
    y, x = np.mgrid[-half:half+1, -half:half+1]
    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)
    gb = np.exp(-0.5 * (x_theta**2 + gamma**2 * y_theta**2) / sigma**2) * np.cos(2 * np.pi * x_theta / lamda)
    return gb

gabor_kernels = []
# Instantiate a bank of 24 Gabor filters (5x5) utilizing diverse orientation angles, wavelengths, and spatial aspect ratios to enhance textural feature representation.
for theta in [0, np.pi/4, np.pi/2, 3*np.pi/4]:
    for lamda in [3, 5, 7]:
        for gamma in [0.5, 1.0]:
            gabor_kernels.append(create_gabor_kernel(ksize=5, sigma=2.0, theta=theta, lamda=lamda, gamma=gamma))

# Aggregate the full filter bank comprising 30 distinct kernels (6 foundational + 24 Gabor configurations).
kernels = basic_kernels + gabor_kernels
cnns = [Convolution(kernel=k, stride=1, padding=0, pool_size=2, pool_stride=2) for k in kernels]

def extract_features_cnn(image_data_array, new_height=256, new_width=256):
    total = len(image_data_array)
    features = None
    for i, img in enumerate(image_data_array):
        # 1. Letterbox resizing algorithm (preserves original aspect ratio by introducing zero-intensity boundary padding).
        # Crucial for maintaining structural fidelity and avoiding morphological distortion of the semantic subjects.
        h, w = img.shape[:2]
        scale = min(new_width / w, new_height / h)
        nw, nh = int(w * scale), int(h * scale)
        
        img_scaled = cv2.resize(img, (nw, nh))
        
        # Validate tensor dimensionality to differentiate between multi-channel RGB (3D) and single-channel grayscale (2D) formats.
        is_color = len(img.shape) == 3
        if is_color:
            img_resized = np.zeros((new_height, new_width, 3), dtype=np.uint8)
        else:
            img_resized = np.zeros((new_height, new_width), dtype=np.uint8)
        
        x_offset = (new_width - nw) // 2
        y_offset = (new_height - nh) // 2
        img_resized[y_offset:y_offset+nh, x_offset:x_offset+nw] = img_scaled

        img_features = []
        # 3. Independent channel-wise feature processing.
        channels = 3 if is_color else 1
        for channel in range(channels):
            img_channel = img_resized[:, :, channel] if is_color else img_resized
            
            # 4. Convolve the selected channel iteratively through the instantiated filter bank.
            for cnn_model in cnns:
                conv_out, pool_out = cnn_model.forward(img_channel)
                # Sequential spatial dimensionality reduction via cascaded max-pooling to extract translation-invariant abstract features.
                # Transformation sequence: 256 -> Conv -> Pool(127) -> Pool(63) -> Pool(31) -> Pool(15)
                pool_out_2 = cnn_model.max_pool2d(pool_out)   # Second pooling stage scaling down to 63x63
                pool_out_3 = cnn_model.max_pool2d(pool_out_2) # Third pooling stage scaling down to 31x31
                pool_out_4 = cnn_model.max_pool2d(pool_out_3) # Fourth pooling stage scaling down to 15x15
                img_features.append(pool_out_4.flatten())
                
        # 5. Concatenate disparate feature maps into a unified monolithic feature vector.
        concat_features = np.concatenate(img_features).astype(np.float32)
        
        # Preallocate the principal feature array exclusively on the initial iteration to strictly optimize memory allocation overhead.
        if features is None:
            features = np.empty((total, len(concat_features)), dtype=np.float32)
            
        features[i] = concat_features
        
        if total > 1 and (i + 1) % 100 == 0:
            print(f"\rExtracting CNN features: {i+1}/{total}", end="")
            
    if total > 1:
        print(f"\rExtracting CNN features: {total}/{total} - Completed!")
        
    if features is None:
        return np.array([])
        
    return features

#############################################################################
################ CONVOLUTIONAL LAYER (WITH BACKPROPAGATION) #################
#############################################################################

class Layer_Convolution:
    def __init__(self, n_filters, filter_size, channels, stride=1, padding=0):
        self.n_filters = n_filters
        self.filter_size = filter_size
        self.channels = channels
        self.stride = stride
        self.padding = padding
        
        # Initialize synaptic weights utilizing He Normal Initialization (specifically calibrated for variance preservation across ReLU activations).
        # Tensor Shape: (n_filters, channels, filter_height, filter_width)
        self.weights = np.random.randn(n_filters, channels, filter_size, filter_size) * np.sqrt(2.0 / (channels * filter_size * filter_size))
        # Initialize bias parameters identically to zero.
        self.biases = np.zeros((n_filters, 1))

    def forward(self, inputs):
        # Retain input tensor reference to facilitate backward gradient propagation computations.
        self.inputs = inputs
        batch_size, channels, h_in, w_in = inputs.shape
        
        # Analytically determine output spatial dimensions.
        h_out = (h_in - self.filter_size + 2 * self.padding) // self.stride + 1
        w_out = (w_in - self.filter_size + 2 * self.padding) // self.stride + 1
        
        # Dynamically apply spatial zero-padding to the input tensor if specified.
        if self.padding > 0:
            self.inputs_padded = np.pad(inputs, ((0,0), (0,0), (self.padding, self.padding), (self.padding, self.padding)), mode='constant')
        else:
            self.inputs_padded = inputs
            
        # Employ sophisticated stride manipulation (stride_tricks) to instantiate a sliding window view, executing fully vectorized local patch extraction without looping constructs.
        shape = (batch_size, channels, h_out, w_out, self.filter_size, self.filter_size)
        strides = (
            self.inputs_padded.strides[0], self.inputs_padded.strides[1],
            self.inputs_padded.strides[2] * self.stride, self.inputs_padded.strides[3] * self.stride,
            self.inputs_padded.strides[2], self.inputs_padded.strides[3]
        )
        windows = np.lib.stride_tricks.as_strided(self.inputs_padded, shape=shape, strides=strides)
        
        # Windows Tensor Shape: (batch, channels, h_out, w_out, filter_size, filter_size)
        # Weights Tensor Shape: (n_filters, channels, filter_size, filter_size)
        # Execute highly optimized tensor dot product operation over the channel, filter_height, and filter_width dimensions.
        out = np.tensordot(windows, self.weights, axes=([1, 4, 5], [1, 2, 3]))
        
        # Resultant Tensor Shape: (batch, h_out, w_out, n_filters). Transpose axes to conform to standardized format and broadcast biases.
        self.output = np.transpose(out, (0, 3, 1, 2)) + self.biases.reshape(1, -1, 1, 1)
                
    def backward(self, dvalues):
        batch_size, n_filters, h_out, w_out = dvalues.shape
        _, channels, f_h, f_w = self.weights.shape
        h_in_pad, w_in_pad = self.inputs_padded.shape[2], self.inputs_padded.shape[3]
        
        # 1. Gradients concerning biases: Extracted via a fully vectorized tensor summation over spatial and batch dimensions.
        self.dbiases = np.sum(dvalues, axis=(0, 2, 3)).reshape(-1, 1)
        
        # 2. Gradients concerning weights: Vectorized leveraging stride_tricks (mirroring the forward pass mechanism).
        shape_w = (batch_size, channels, h_out, w_out, f_h, f_w)
        strides_w = (
            self.inputs_padded.strides[0], self.inputs_padded.strides[1],
            self.inputs_padded.strides[2] * self.stride, self.inputs_padded.strides[3] * self.stride,
            self.inputs_padded.strides[2], self.inputs_padded.strides[3]
        )
        windows = np.lib.stride_tricks.as_strided(self.inputs_padded, shape=shape_w, strides=strides_w)
        self.dweights = np.tensordot(dvalues, windows, axes=([0, 2, 3], [0, 2, 3]))
        
        # 3. Gradients concerning inputs: Executed via high-performance vectorized transposed convolution methodology.
        # Implement dilation on upstream gradients strictly proportional to the convolution stride parameter.
        dvalues_dilated = np.zeros((batch_size, n_filters, h_in_pad + f_h - 1, w_in_pad + f_w - 1), dtype=dvalues.dtype)
        dvalues_dilated[:, :, f_h-1:f_h-1+h_out*self.stride:self.stride, f_w-1:f_w-1+w_out*self.stride:self.stride] = dvalues
        
        # Spatially rotate synaptic weight kernels by 180 degrees for valid cross-correlation.
        weights_rot = self.weights[:, :, ::-1, ::-1]
        
        # Extract sliding windows derived from the dilated gradient tensor.
        shape_d = (batch_size, n_filters, h_in_pad, w_in_pad, f_h, f_w)
        strides_d = (
            dvalues_dilated.strides[0], dvalues_dilated.strides[1],
            dvalues_dilated.strides[2], dvalues_dilated.strides[3],
            dvalues_dilated.strides[2], dvalues_dilated.strides[3]
        )
        dvalues_windows = np.lib.stride_tricks.as_strided(dvalues_dilated, shape=shape_d, strides=strides_d)
        
        # Compute final input gradients via tensor convolution.
        dinputs_padded = np.tensordot(dvalues_windows, weights_rot, axes=([1, 4, 5], [0, 2, 3]))
        dinputs_padded = np.transpose(dinputs_padded, (0, 3, 1, 2))
        
        # Crop any previously applied padding to restore identical dimensional consistency with the original input tensor.
        if self.padding > 0:
            self.dinputs = dinputs_padded[:, :, self.padding:-self.padding, self.padding:-self.padding]
        else:
            self.dinputs = dinputs_padded
            
    def get_parameters(self):
        return self.weights, self.biases
    
    def set_parameters(self, weights, biases):
        self.weights = weights
        self.biases = biases

#############################################################################
################ MAX POOLING LAYER (WITH BACKPROPAGATION) ###################
#############################################################################

class Layer_MaxPooling:
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride

    def forward(self, inputs):
        self.inputs = inputs
        batch_size, channels, h_in, w_in = inputs.shape
        h_out = (h_in - self.pool_size) // self.stride + 1
        w_out = (w_in - self.pool_size) // self.stride + 1
        
        # Bypass iterative loops by fully vectorizing operations utilizing strided sliding window representations.
        shape = (batch_size, channels, h_out, w_out, self.pool_size, self.pool_size)
        strides = (
            inputs.strides[0], inputs.strides[1],
            inputs.strides[2] * self.stride, inputs.strides[3] * self.stride,
            inputs.strides[2], inputs.strides[3]
        )
        self.windows = np.lib.stride_tricks.as_strided(inputs, shape=shape, strides=strides)
        
        # Extract localized suprema within pooling boundaries (axes 4 and 5 dictate the pool filter spatial receptive field).
        self.output = np.max(self.windows, axis=(4, 5))
        
    def backward(self, dvalues):
        batch_size, channels, h_out, w_out = dvalues.shape
        self.dinputs = np.zeros_like(self.inputs)
        
        # Compute a boolean matrix masking only the maximal nodes actively engaged during the forward propagation sequence.
        max_vals = np.max(self.windows, axis=(4, 5), keepdims=True)
        mask = (self.windows == max_vals)
        
        # Route upstream gradients strictly adhering to the generated boolean mask.
        dvalues_expanded = dvalues[:, :, :, :, None, None]
        dinputs_windows = mask * dvalues_expanded
        
        # Project gradients back into input dimensions employing highly constrained micro-loops tailored to the kernel size, avoiding intractable macroscopic spatial iteration.
        for i in range(self.pool_size):
            for j in range(self.pool_size):
                self.dinputs[:, :, i:i+h_out*self.stride:self.stride, j:j+w_out*self.stride:self.stride] += dinputs_windows[:, :, :, :, i, j]
                        
#############################################################################
############## FLATTEN LAYER (DIMENSIONALITY REDUCTION FOR DENSE) ###########
#############################################################################
class Layer_Flatten:
    def forward(self, inputs):
        self.inputs = inputs
        self.output = inputs.reshape(inputs.shape[0], -1)
    def backward(self, dvalues):
        self.dinputs = dvalues.reshape(self.inputs.shape)

#############################################################################
############## BATCH NORMALIZATION FOR CONVOLUTIONAL OPERATIONS (4D) ########
#############################################################################
class Layer_BatchNormalization:
    def __init__(self, channels, momentum=0.9, epsilon=1e-5):
        # Utilize standard parameter nomenclature ('weights', 'biases') to ensure automated parameter modification by the chosen optimizer.
        self.weights = np.ones((1, channels, 1, 1)) # Serves as the scale parameter (Gamma).
        self.biases = np.zeros((1, channels, 1, 1)) # Serves as the shift parameter (Beta).
        self.momentum = momentum
        self.epsilon = epsilon
        # Persist moving statistical aggregates for unbiased evaluation during inference regimes.
        self.running_mean = np.zeros((1, channels, 1, 1))
        self.running_var = np.zeros((1, channels, 1, 1))
        
    def forward(self, inputs):
        self.inputs = inputs
        
        # The training boolean flag undergoes automated configuration within the parent Model.forward() routine.
        if getattr(self, 'training', True):
            self.mean = np.mean(inputs, axis=(0, 2, 3), keepdims=True)
            self.var = np.var(inputs, axis=(0, 2, 3), keepdims=True)
            
            # Recursively update the exponential moving average estimations.
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * self.mean
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * self.var
        else:
            self.mean = self.running_mean
            self.var = self.running_var
            
        self.x_centered = inputs - self.mean
        self.std = np.sqrt(self.var + self.epsilon)
        self.x_norm = self.x_centered / self.std
        self.output = self.weights * self.x_norm + self.biases
        
    def backward(self, dvalues):
        N = dvalues.shape[0] * dvalues.shape[2] * dvalues.shape[3]
        
        # Derive gradients for scale (Gamma) and shift (Beta) trainable parameters.
        self.dweights = np.sum(dvalues * self.x_norm, axis=(0, 2, 3), keepdims=True)
        self.dbiases = np.sum(dvalues, axis=(0, 2, 3), keepdims=True)
        
        # Backpropagate gradients strictly through the normalization function to supply the preceding convolutional layer.
        dx_norm = dvalues * self.weights
        dvar = np.sum(dx_norm * self.x_centered * -0.5 * (self.var + self.epsilon)**(-1.5), axis=(0, 2, 3), keepdims=True)
        dmean = np.sum(dx_norm * -1.0 / self.std, axis=(0, 2, 3), keepdims=True) + dvar * np.mean(-2.0 * self.x_centered, axis=(0, 2, 3), keepdims=True)
        
        self.dinputs = (dx_norm / self.std) + (dvar * 2.0 * self.x_centered / N) + (dmean / N)
        
    # Accommodate parameter retrieval and injection semantics intended for state serialization via Pickling.
    def get_parameters(self):
        return self.weights, self.biases, self.running_mean, self.running_var
        
    def set_parameters(self, weights, biases, running_mean, running_var):
        self.weights = weights
        self.biases = biases
        self.running_mean = running_mean
        self.running_var = running_var

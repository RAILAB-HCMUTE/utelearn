# Class Cross Entropy Loss

try:
    import cupy as np
    # Test cuBLAS initialization early to catch Windows DLL Lazy-Load errors
    _ = np.tensordot(np.ones((2, 2)), np.ones((2, 2)), axes=1)
except Exception as e:
    import warnings
    warnings.warn(f"CuPy failed to load GPU core library (cuBLAS): {e}\n=> Automatically switched to NumPy (CPU). Please install 'cupy-cuda12x' to fix this.")
    import numpy as np
import math

# Loss Class
class Loss:
    # Calculate the data and regulazation losses given
    # the output and the ground truth values
    def calculate(self,output,y):
        #Calculate sample losses:
        sample_losses = self.forward(output,y)
        #Calculate mean loss:
        data_loss = np.mean(sample_losses)
        #Return loss:
        return data_loss
    
# Cross Entropy Loss Class
class Loss_CategoricalCrossentropy(Loss): 

    # Forward Pass
    def forward(self, y_pred, y_true):
        samples = len(y_pred)

        # Clip both sides to not drag mean toward any values
        y_pred_clipped = np.clip(y_pred,1e-7,1-1e-7) #1e-7 is added to avoid division by 0

        # Probabilities for target values only if categorical labels

        if len(y_true.shape) == 1: # The array is 1D
            correct_confidence = y_pred_clipped[
                range(samples),
                y_true
            ]
        elif len(y_true.shape) == 2: # The array is 2D
            correct_confidence = np.sum(
                y_pred_clipped*y_true,
                axis = 1
            )

        # Losses calculation
        negative_log_likelihoods = -np.log(correct_confidence)
        return negative_log_likelihoods

    # Backward Pass
    def backward(self, dvalues, y_true):
        # Determine the number of samples
        samples = len(dvalues)
        # Determine the number of labels in each sample
        # We use the first sample to count
        labels = len(dvalues[0])

        # if labels are sparse, turn them into one vector
        if len(y_true.shape) == 1:
            y_true = np.eye(labels)[y_true]

        # Calculate gradient
        self.dinputs = - y_true / dvalues
        # Normalize gradient
        self.dinputs = self.dinputs / samples

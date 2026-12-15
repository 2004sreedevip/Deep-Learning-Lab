"""Basic activation functions; these were not experiments in the supplied notebook."""
import numpy as np

def relu(x):
    """Element-wise ReLU."""
    return np.maximum(0, x)

def sigmoid(x):
    """Element-wise sigmoid."""
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def tanh(x):
    """Element-wise hyperbolic tangent."""
    return np.tanh(x)

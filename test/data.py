# Write functions to generate linear and XOR data

import numpy as np

# Generate linear data
def generate_linear_data(n=100):
    x = np.random.rand(n, 2)

    y = (x[:, 0] + x[:, 1] > 1).astype(int)

    return x, y


# Generate XOR data
def generate_xor_data(n=200):
    x = np.random.rand(n, 2)

    y = ((x[:, 0] > 0.5) ^ (x[:, 1] > 0.5)).astype(int)

    return x, y

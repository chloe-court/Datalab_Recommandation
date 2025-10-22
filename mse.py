import numpy as np

def evaluate_matrix(matrix_constructed, matrix_validation):
    mask = ~np.isnan(matrix_validation)
    diff = matrix_validation - matrix_constructed
    mse = np.mean((diff[mask])**2)
    return mse
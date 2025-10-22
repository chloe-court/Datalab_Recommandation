import numpy as np

class MatrixFactorization:
    def __init__(self, R, l=0.1, mu=0.01):
        self.R=R
        self.l=l 
        self.mu=mu # regularization parameter
    
    def compute_cost(self, I,U):
        R_hat = I @ U.T
        diff = np.zeros_like(self.R)
        diff[~np.isnan(self.R)] = (self.R - R_hat)[~np.isnan(self.R)]
        error = np.linalg.norm(diff)**2
        reg = self.l * np.linalg.norm(I)**2 + self.mu * np.linalg.norm(U)**2
        return error + reg
    
    def compute_cost_derivatives(self, I, U):
        R_hat = I @ U.T
        diff = np.zeros_like(self.R)
        diff[~np.isnan(self.R)] = (self.R - R_hat)[~np.isnan(self.R)]
        dI = -2 * (diff @ U) + 2 * self.l * I
        dU = -2 * (diff.T @ I) + 2 * self.mu * U
        return dI, dU
    
    def fit_gradient_descent(self, k=10, epochs=1000, lr=0.001):
        n_movies, n_items = self.R.shape
        I = np.random.normal(scale=1./k, size=(n_movies, k))
        U = np.random.normal(scale=1./k, size=(n_items, k))
        
        for epoch in range(epochs):
            dI, dU = self.compute_cost_derivatives(I, U)
            I -= lr * dI
            U -= lr * dU
            
            if epoch % 100 == 0:
                cost = self.compute_cost(I, U)
                print(f'Epoch {epoch}, Cost: {cost}')
        
        self.I = I
        self.U = U

    def predict(self):
        return self.I @ self.U.T    
    

# import numpy as np

# def initial_matrix(features_I:int, features_U:int, num_features:int):
#     return np.random.rand(features_I, num_features), np.random.rand(num_features, features_U)

# def update_als(table: np.ndarray, matrix_I: np.ndarray, matrix_U: np.ndarray, lambda_reg:float, mu_reg:float):
    
#     matrix_I = table @ matrix_U @ np.linalg.inv(matrix_U.T @ matrix_U + lambda_reg * np.eye(matrix_U.shape[0]))
    
#     matrix_U = np.linalg.inv(matrix_I.T @ matrix_I + mu_reg * np.eye(matrix_I.shape[1])) @ matrix_I.T @ table

# def als_method(table: np.ndarray, num_features:int=10, num_iterations_max:int=10, lambda_reg:float=.1, mu_reg:float=.1):
#     matrix_I, matrix_U = initial_matrix(table.shape[0], table.shape[1], num_features)
    
#     for _ in range(num_iterations_max):
#         matrix_I, matrix_U = update_als(table, matrix_I, matrix_U, lambda_reg, mu_reg)
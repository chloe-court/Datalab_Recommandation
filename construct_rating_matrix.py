import numpy as np
from sklearn.neighbors import NearestNeighbors

class ConstructRatingMatrix:
    def __init__(self, M, eig_val, eig_vec):
        self.M = M
        self.eig_val = eig_val
        self.eig_vec = eig_vec

    def complete(self, lambda_reg=5.0, ratio_k_known=0.5):

        completed_matrix = np.zeros_like(self.M)
        
        for i in range(self.M.shape[0]):
            mask = ~np.isnan(self.M[i])
            n_known = np.sum(mask)
            if n_known == 0:
                print(f"Warning {i}: Only nans in row, returning zero row")
            else:
                k_effective = min(len(self.eig_val), max(1, int(ratio_k_known * n_known)))
                U = self.eig_vec[mask, :k_effective]
                # theta_optimal = np.linalg.solve(U.T @ U + lambda_reg * np.diag(self.eig_val[:k_effective]), U.T @ self.M[i, mask])
                theta_optimal = np.linalg.solve(U.T @ U + lambda_reg * np.diag(np.ones(k_effective)), U.T @ self.M[i, mask])
                
                completed_matrix[i, :] = self.eig_vec[:, :k_effective] @ theta_optimal
        return completed_matrix
    
    def complete_using_knn(self, n_vect=3, k=5):

        position = self.eig_vec[:, :n_vect]
        nbrs = NearestNeighbors(n_neighbors=k, algorithm='auto').fit(position)
        _, indices_nbrs = nbrs.kneighbors(position)
        completed_matrix = np.zeros_like(self.M)
        
        for i in range(completed_matrix.shape[1]):
            count = 1e-6 + np.zeros(completed_matrix.shape[0])
            for k in indices_nbrs[i]:
                mask = ~np.isnan(self.M[:, k]) * (count<5)
                completed_matrix[mask, i] += self.M[mask, k]
                count += mask.astype(np.float16)
            
            completed_matrix[:, i] = completed_matrix[:, i] / count 
        
        return completed_matrix
 
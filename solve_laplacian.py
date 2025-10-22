import numpy as np
import scipy

class SolveLaplacian:
    def __init__(self, weights, k):
        self.weights = weights
        self.k = k


    def solve_dense_L(self):
        D = np.diag(np.sum(self.weights, axis=1))
        L = D - self.weights
        eigvals, eigvecs = scipy.linalg.eigh(a = L, b = D, subset_by_index=[0, self.k-1])
        
        return eigvals, eigvecs
    
    def solve_sparse_L(self):
        D = np.diag(np.sum(self.weights, axis=1))
        L = D - self.weights
        eigvals, eigvecs = scipy.sparse.linalg.eigsh(L, M=D, k=self.k, which='SM')
        
        return eigvals, eigvecs
    
    
        
        
import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

class FindWeights:
    def __init__(self, M_edges, M):
        self.M_edges = M_edges
        self.M = M

    def find_weights_gaussian(self, t, n_jobs=-1):
        '''
        Compute the weights for the edges in the graph using parallel processing.
        Parameters:
        - t: float, parameter for the weight calculation
        - n_jobs: int, number of parallel jobs to run (default: -1, use all available cores)
        '''
        n = self.M_edges.shape[0]
        weights = np.zeros_like(self.M_edges, dtype=float)

        # Get the indices of the edges (where M_edges == 1)
        rows, cols = np.where(self.M_edges == 1)
        
        # Iterable of edges to process
        edges_to_process = zip(rows, cols)
        
        def compute_weight(i, j):
            # return i, j, 1
            diff = np.nan_to_num(self.M[i] - self.M[j], nan=0.0)
            norm = np.linalg.norm(diff)
            mask_i = ~np.isnan(self.M[i])
            mask_j = ~np.isnan(self.M[j])
            cardinal_mask_common = (mask_i * mask_j).sum()
            if cardinal_mask_common==0:
                return i, j, 0.05
            return i, j, max(.05, np.exp(-(norm ** 2/(cardinal_mask_common)) / (t ** 2)))

        results = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(compute_weight)(i, j)
            for i, j in tqdm(edges_to_process, desc="Weights computation", total=len(rows))
        )

        # Reconstruct the weights matrix
        for i, j, w in results:
            weights[i, j] = w

        return weights
    
    def compute_similarity_for_edge(self, i, j, method="cosine"):
        """
        Compute the similarity between index i and j using the specified method.
        """
        mask = ~np.isnan(self.M[i]) & ~np.isnan(self.M[j])
        if np.sum(mask) == 0:
            return i, j, 0.0

        u_i = self.M[i, mask]
        u_j = self.M[j, mask]

        if method == "cosine":
            norm_i, norm_j = np.linalg.norm(u_i), np.linalg.norm(u_j)
            if norm_i == 0 or norm_j == 0:
                sim = 0.0
            else:
                sim = np.dot(u_i, u_j) / (norm_i * norm_j)

        elif method == "pearson":
            if np.std(u_i) == 0 or np.std(u_j) == 0:
                sim = 0.0
            else:
                sim = np.corrcoef(u_i, u_j)[0, 1]
        else:
            raise ValueError("Unknown similarity method")

        return i, j, sim

    def find_weights_similarity(self, method="cosine", normalize=True, epsilon=1e-3, n_jobs=-1):
        """
        Compute the weights for the edges in the graph using similarity measures.
        """
        n = self.M_edges.shape[0]
        weights = np.zeros_like(self.M_edges, dtype=float)

        # List of edges to process (only upper triangle to avoid duplicates)
        rows, cols = np.where(np.triu(self.M_edges, k=1) == 1)
        edges_to_process = list(zip(rows, cols))

        results = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(self.compute_similarity_for_edge)(i, j, method)
            for i, j in tqdm(edges_to_process, desc=f"Computing {method} weights", total=len(edges_to_process))
        )

        # Reconstruct the weights matrix
        for i, j, w in results:
            weights[i, j] = w
            weights[j, i] = w  # symmetric

        # Replace NaN and inf values with 0
        weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)

        # normalize the weights to [0, 1] range if required
        if normalize:
            mask = self.M_edges == 1
            vals = weights[mask]
            if np.any(vals):
                w_min, w_max = np.min(vals), np.max(vals)
                if w_max != w_min:
                    weights[mask] = (vals - w_min) / (w_max - w_min)

        # Apply epsilon threshold to avoid zero weights when there is an edge
        weights[self.M_edges == 1] = np.maximum(weights[self.M_edges == 1], epsilon)

        return weights

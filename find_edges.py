import numpy as np
from tqdm import tqdm
from scipy.sparse.csgraph import connected_components

class FindEdges:
    def __init__(self, M):
        self.M = M

    def connect_graph(self, adjacency_matrix):
        """
        Connect a graph by adding the minimum number of edges,
        using precomputed similarity for speed.
        """
        adj = adjacency_matrix.copy()
        n_components, labels = connected_components(adj, directed=False)

        if n_components == 1:
            print("Graph is already connected.")
            return adj

        print(f"Graph has {n_components} disconnected components. Connecting them...")

        valid_mask = ~np.isnan(self.M)
        M_filled = np.nan_to_num(self.M, nan=0.0)

        # Compute similarity matrix with scaling by sqrt of valid counts
        valid_counts = valid_mask @ valid_mask.T
        raw_similarity = M_filled @ M_filled.T
        similarity_matrix = raw_similarity * np.sqrt(valid_counts)

        # fill NaN and -inf
        similarity_matrix[np.isnan(similarity_matrix)] = -np.inf

        # Start with the largest component
        component_sizes = np.bincount(labels)
        components = np.argsort(-component_sizes)  # descending order
        connected = {components[0]}
        remaining = set(components[1:])

        edges_to_add = []

        # For each remaining component, find the best edge to a connected component
        while remaining:
            best_edge = None
            best_similarity = -np.inf
            component_to_add = None

            for comp in remaining:
                nodes_in_comp = np.where(labels == comp)[0]
                # Find nodes in connected components
                nodes_connected = np.where(np.isin(labels, list(connected)))[0]

                # Extract submatrix of similarities
                sub_sim = similarity_matrix[np.ix_(nodes_connected, nodes_in_comp)]

                # Find the maximum similarity in this submatrix
                idx = np.unravel_index(np.argmax(sub_sim), sub_sim.shape)
                j = nodes_connected[idx[0]]
                i = nodes_in_comp[idx[1]]
                sim = sub_sim[idx]

                if sim > best_similarity:
                    best_similarity = sim
                    best_edge = (i, j)
                    component_to_add = comp

            # Add the best edge
            i, j = best_edge
            adj[i, j] = 1
            adj[j, i] = 1
            edges_to_add.append((i, j))

            # Update sets
            connected.add(component_to_add)
            remaining.remove(component_to_add)

        print(f"Added {len(edges_to_add)} edges to connect the graph.")
        return adj
    
    def method_genres(self, genre_table="namesngenre.npy"):
        """
        Create a graph based on movie genres.
        """
        data = np.load(genre_table, allow_pickle=True)

        # data[:, 1] = genres columns ("Adventure|Comedy|...")
        all_genres = sorted({genre for genres in data[:, 1] for genre in genres.split('|')})

        # Create binary genre matrix
        binary_matrix = np.zeros((len(data), len(all_genres)), dtype=int)

        # Fill the binary genre matrix
        for i, genres in enumerate(data[:, 1]):
            for genre in genres.split('|'):
                binary_matrix[i, all_genres.index(genre)] = 1

        # Dot product to count common genres
        common_genres = binary_matrix @ binary_matrix.T

        # At least one common genre to create an edge
        edges = (common_genres >= 1).astype(int)

        edges = self.connect_graph(edges)

        # Make sure no movie is connected to themselves
        np.fill_diagonal(edges, 0)
        
        print("Movies with ≥1 edge:", np.sum(edges.sum(axis=1) >= 1), "/", edges.shape[0])
        assert np.all(edges.sum(axis=1) >= 1), "Some movies have less than 1 edges."

        # Show the percentage of non-zero entries in the edges matrix
        print("Density of edges matrix:", np.sum(edges) / edges.size)

        return edges
    
    def method_common_users(self, threshold=5):
        A = (~np.isnan(self.M)).astype(int)  # 1 if graded, 0 otherwise
        
        # Dot product to count the common users
        # (A @ A.T)[i, j] = nb users that were both graded by movie i and movie j
        common_counts = A @ A.T

        # At least 'threshold' common users to create an edge
        edges = (common_counts >= threshold).astype(int)
        # Ensure the graph is connected

        edges = self.connect_graph(edges)

        # Make sure no movie is connected to themselves
        np.fill_diagonal(edges, 0)
        print("threshold", threshold)
        print(np.sum(edges.sum(axis=1) >= 5))
        print(np.sum(edges.sum(axis=1) >= 3))
        print(np.sum(edges.sum(axis=1) >= 1))

        assert np.all(edges.sum(axis=1) >= 1), "Some movies have less than 1 edges."


        # Show the percentage of non-zero entries in the edges matrix
        print("Density of edges matrix:", np.sum(edges) / edges.size)

        return edges

    def method_knn(self, k=10, method="cosine"):
        """
        Create a k-NN graph based on movie similarities.
        Keeps all neighbors if less than k, otherwise keeps the top-k most similar.
        """
        edges = self.method_genres()
        n_nodes = edges.shape[0]

        # Precompute similarities for all candidate edges
        sims = dict()
        rows, cols = np.where(np.triu(edges, k=1) == 1)
        for i, j in tqdm(zip(rows, cols), desc="Computing similarities", total=len(rows)):
            mask = ~np.isnan(self.M[i]) & ~np.isnan(self.M[j])
            u_i, u_j = self.M[i, mask], self.M[j, mask]

            if len(u_i) == 0:
                sim = 0
            elif method == "cosine":
                norm_i, norm_j = np.linalg.norm(u_i), np.linalg.norm(u_j)
                sim = 0 if norm_i == 0 or norm_j == 0 else np.dot(u_i, u_j) / (norm_i * norm_j)
            elif method == "pearson":
                sim = 0 if np.std(u_i) == 0 or np.std(u_j) == 0 else np.corrcoef(u_i, u_j)[0, 1]
            else:
                raise ValueError("Unknown similarity method")
            sims[(i, j)] = sim
            sims[(j, i)] = sim  # symmetric

        # Apply k-NN filtering
        for i in range(n_nodes):
            neighbors_possible = [j for j in range(n_nodes) if edges[i, j] == 1 and i != j]

            if len(neighbors_possible) <= k:
                top_neighbors = neighbors_possible
            else:
                # Get similarities for all neighbors
                neighbors_info = [(j, sims.get((i, j), 0)) for j in neighbors_possible]
                # Sort by similarity descending
                neighbors_info_sorted = sorted(neighbors_info, key=lambda x: x[1], reverse=True)
                top_neighbors = [j for j, _ in neighbors_info_sorted[:k]]

            # Reset row and set top neighbors
            edges[i, :] = 0
            edges[i, top_neighbors] = 1

        # Make graph symmetric
        edges = np.maximum(edges, edges.T)

        print("Density of k-NN edges matrix:", np.sum(edges) / edges.size)
        return edges
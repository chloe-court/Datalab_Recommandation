
import numpy as np
import argparse
from matrix_factorization import MatrixFactorization

from find_edges import FindEdges
from find_weights import FindWeights
from solve_laplacian import SolveLaplacian
from construct_rating_matrix import ConstructRatingMatrix 
from normalize_column import normalize_table, unnormalize_table

from mse import evaluate_matrix


def main(table):

    reconstructed = build_one_matrix(table, normalize="users", method="laplacian", graph_over_users=True, reconstruction_ratio_k_known=.7, threshold_graph=7, lambda_reg=3e-3)
    return reconstructed

def build_one_matrix(table, method:str="laplacian",  normalize:str="none", graph_over_users:bool=True, k:int = 20, epochs:int = 200, lr:float = 0.001, lambda_reg:float = 3e-4, mu_reg:float = 5.0, threshold_graph:int = 7, reconstruction_ratio_k_known=.7):
    """
    methods: "laplacian" or "matrix_factorization" or "zero_prediction"
    normalize: "none" or "users_then_movies" or "movies_then_users" or "movies" or "users"
    """

    if normalize == "users_then_movies":
        normalized_table_rows, mean_table_row, std_table_row = normalize_table(table.T)
        normalized_table, mean_table_column_rows, std_table_column_rows = normalize_table(normalized_table_rows.T)
    elif normalize == "movies_then_users":
        normalized_table_column, mean_table_column, std_table_column = normalize_table(table)
        normalized_table_column_rows_transposed, mean_table_column_rows, std_table_column_rows = normalize_table(normalized_table_column.T)
        normalized_table = normalized_table_column_rows_transposed.T
    elif normalize == "movies":
        normalized_table_column, mean_table_column, std_table_column = normalize_table(table)
        normalized_table = normalized_table_column
    elif normalize == "users":
        normalized_table_rows, mean_table_row, std_table_row = normalize_table(table.T)
        normalized_table = normalized_table_rows.T
    elif normalize == "triple_norm":# users movies users
        normalized_table_rows, mean_table_row, std_table_row = normalize_table(table.T)
        normalized_table, mean_table_column_rows, std_table_column_rows = normalize_table(normalized_table_rows.T)
        normalized_table, mean_table_column_rows_2, std_table_column_rows_2 = normalize_table(normalized_table.T)
        normalized_table = normalized_table.T
    elif normalize == "triple_norm_2": # movies users movies
        normalized_table_column, mean_table_column, std_table_column = normalize_table(table)
        normalized_table_column_rows_transposed, mean_table_column_rows, std_table_column_rows = normalize_table(normalized_table_column.T)
        normalized_table, mean_table_column_rows_2, std_table_column_rows_2 = normalize_table(normalized_table_column_rows_transposed.T)
    elif normalize == "4_norm":# users movies users movies
        normalized_table_rows, mean_table_row, std_table_row = normalize_table(table.T)
        normalized_table, mean_table_column_rows, std_table_column_rows = normalize_table(normalized_table_rows.T)
        normalized_table, mean_table_column_rows_2, std_table_column_rows_2 = normalize_table(normalized_table.T)
        normalized_table, mean_table_column_rows_3, std_table_column_rows_3 = normalize_table(normalized_table.T)
    elif normalize == "4_norm_2":# movies users movies users
        normalized_table_column, mean_table_column, std_table_column = normalize_table(table)
        normalized_table_column_rows_transposed, mean_table_column_rows, std_table_column_rows = normalize_table(normalized_table_column.T)
        normalized_table, mean_table_column_rows_2, std_table_column_rows_2 = normalize_table(normalized_table_column_rows_transposed.T)
        normalized_table, mean_table_column_rows_3, std_table_column_rows_3 = normalize_table(normalized_table.T)
        normalized_table = normalized_table.T

    else:
        assert normalize == "none"
        normalized_table = table
    
    
    if method == "laplacian":  
        if graph_over_users:
            table_to_use = normalized_table
        else:
            table_to_use = normalized_table.T  
                   
        fe = FindEdges(table_to_use)
        edges = fe.method_common_users(threshold=threshold_graph)
        #edges = fe.method_genres(genre_table="namesngenre.npy")
        #edges = fe.method_knn(k=10, method="cosine")

        print("edges found")
        
        fw = FindWeights(edges, table_to_use)
        weights = fw.find_weights_gaussian(t=1.0)
        # weights = fw.find_weights_similarity(method="cosine", normalize=True, epsilon=1e-3, n_jobs=-1)
        print("weights found")

        sl = SolveLaplacian(weights, k=k)
        eigen_values, eigen_vectors = sl.solve_sparse_L()
        # eigen_values, eigen_vectors = sl.solve_dense_L()
        print("eigen vectors found")

        
        cr = ConstructRatingMatrix(M=table_to_use.T, eig_val=eigen_values[:k], eig_vec=eigen_vectors[:,:k])
        
        completed_matrix_pre_transposition = cr.complete(ratio_k_known=reconstruction_ratio_k_known, lambda_reg=lambda_reg)
        
        if graph_over_users:
            completed_matrix = completed_matrix_pre_transposition.T
        else:
            completed_matrix = completed_matrix_pre_transposition
            
    elif method == "matrix_factorization":
        mf = MatrixFactorization(normalized_table, l=lambda_reg, mu=mu_reg)
        mf.fit_gradient_descent(k=k, epochs=epochs, lr=lr)
        completed_matrix = mf.predict()

    # print(completed_matrix[:10, :10])
    # print(normalized_table[:10, :10]-completed_matrix[:10, :10])
    
    elif method == "zero_prediction":
        completed_matrix = np.zeros_like(normalized_table)
    else: 
        raise ValueError("Unknown method")

    
    if normalize == "users_then_movies":
        unnormalized_completed_row = unnormalize_table(completed_matrix, mean_table_column_rows, std_table_column_rows)
        unnormalized_completed_matrix = np.clip(unnormalize_table(unnormalized_completed_row.T, mean_table_row, std_table_row).T, 0.5, 10)
    elif normalize == "movies_then_users":
        unnormalized_completed_matrix_column_transposed = unnormalize_table(completed_matrix.T, mean_table_column_rows, std_table_column_rows)
        unnormalized_completed_matrix_column = unnormalized_completed_matrix_column_transposed.T
        unnormalized_completed_matrix = np.clip(unnormalize_table(unnormalized_completed_matrix_column, mean_table_column, std_table_column), 0.5, 10)
    elif normalize == "movies":
        unnormalized_completed_matrix = np.clip(unnormalize_table(completed_matrix, mean_table_column, std_table_column), 0.5, 10)
    elif normalize == "users":
        unnormalized_completed_matrix = np.clip(unnormalize_table(completed_matrix.T, mean_table_row, std_table_row).T, 0.5, 10)
    elif normalize == "triple_norm":
        unormalized_table_p = unnormalize_table(completed_matrix.T, mean_table_column_rows_2, std_table_column_rows_2)
        unormalized_table_p = unormalized_table_p.T
        
        unnormalized_completed_row = unnormalize_table(unormalized_table_p, mean_table_column_rows, std_table_column_rows)
        unnormalized_completed_matrix = np.clip(unnormalize_table(unnormalized_completed_row.T, mean_table_row, std_table_row).T, 0.5, 10)
    elif normalize == "triple_norm_2":
        unnormalized_completed_matrix_column_transposed = unnormalize_table(completed_matrix, mean_table_column_rows_2, std_table_column_rows_2)
        unnormalized_completed_matrix_column_transposed = unnormalize_table(unnormalized_completed_matrix_column_transposed.T, mean_table_column_rows, std_table_column_rows)
        unnormalized_completed_matrix_column = unnormalized_completed_matrix_column_transposed.T
        unnormalized_completed_matrix = np.clip(unnormalize_table(unnormalized_completed_matrix_column, mean_table_column, std_table_column), 0.5, 10)
    
    
    elif normalize == "4_norm":
        unormalized_table_p = unnormalize_table(completed_matrix, mean_table_column_rows_3, std_table_column_rows_3)
        unormalized_table_p = unnormalize_table(unormalized_table_p.T, mean_table_column_rows_2, std_table_column_rows_2)
        unormalized_table_p = unormalized_table_p.T
        
        unnormalized_completed_row = unnormalize_table(unormalized_table_p, mean_table_column_rows, std_table_column_rows)
        unnormalized_completed_matrix = np.clip(unnormalize_table(unnormalized_completed_row.T, mean_table_row, std_table_row).T, 0.5, 10)
    
    elif normalize == "4_norm_2":
        unnormalized_completed_matrix_column_transposed = unnormalize_table(completed_matrix.T, mean_table_column_rows_3, std_table_column_rows_3)
        unnormalized_completed_matrix_column_transposed = unnormalize_table(unnormalized_completed_matrix_column_transposed.T, mean_table_column_rows_2, std_table_column_rows_2)
        unnormalized_completed_matrix_column_transposed = unnormalize_table(unnormalized_completed_matrix_column_transposed.T, mean_table_column_rows, std_table_column_rows)
        unnormalized_completed_matrix_column = unnormalized_completed_matrix_column_transposed.T
        unnormalized_completed_matrix = np.clip(unnormalize_table(unnormalized_completed_matrix_column, mean_table_column, std_table_column), 0.5, 10)
    
    else:
        unnormalized_completed_matrix = np.clip(completed_matrix, 0.5, 10)


    return unnormalized_completed_matrix



def find_optimal_lambda(table, method:str="laplacian",  normalize:str="none", graph_over_users:bool=True, k:int = 20, epochs:int = 200, lr:float = 0.001, lambda_reg:float = 3e-4, mu_reg:float = 5.0, threshold_graph:int = 7, reconstruction_ratio_k_known=.7):
    """
    methods: "laplacian" or "matrix_factorization" or "zero_prediction"
    normalize: "none" or "users_then_movies" or "movies_then_users" or "movies" or "users"
    """

    if normalize == "users_then_movies":
        normalized_table_rows, mean_table_row, std_table_row = normalize_table(table.T)
        normalized_table, mean_table_column_rows, std_table_column_rows = normalize_table(normalized_table_rows.T)
    elif normalize == "movies_then_users":
        normalized_table_column, mean_table_column, std_table_column = normalize_table(table)
        normalized_table_column_rows_transposed, mean_table_column_rows, std_table_column_rows = normalize_table(normalized_table_column.T)
        normalized_table = normalized_table_column_rows_transposed.T
    elif normalize == "movies":
        normalized_table_column, mean_table_column, std_table_column = normalize_table(table)
        normalized_table = normalized_table_column
    elif normalize == "users":
        normalized_table_rows, mean_table_row, std_table_row = normalize_table(table.T)
        normalized_table = normalized_table_rows.T
    else:
        assert normalize == "none"
        normalized_table = table
    
    
    if graph_over_users:
        table_to_use = normalized_table
    else:
        table_to_use = normalized_table.T  
                
    fe = FindEdges(table_to_use)
    # edges = fe.method_common_users(threshold=threshold_graph)
    edges = fe.method_knn(k=100, method="cosine")
    #edges = fe.method_knn(k=10, method="cosine")
    print("edges found")
    
    fw = FindWeights(edges, table_to_use)
    weights = fw.find_weights_gaussian(t=1.0)
    # weights = fw.find_weights_similarity(method="cosine", normalize=True, epsilon=1e-3, n_jobs=-1)
    print("weights found")

    sl = SolveLaplacian(weights, k=k)
    eigen_values, eigen_vectors = sl.solve_sparse_L()
    # eigen_values, eigen_vectors = sl.solve_dense_L()
    print("eigen vectors found")

    
    cr = ConstructRatingMatrix(M=table_to_use.T, eig_val=eigen_values[:k], eig_vec=eigen_vectors[:,:k])
    table_val = np.load("ratings_test.npy")

    for lambda_regu in [3**(-k) for k in range(-2, 15)]:
        # completed_matrix_pre_transposition = cr.complete_using_knn(n_vect=1, k=knn_value)
        completed_matrix_pre_transposition = cr.complete(ratio_k_known=reconstruction_ratio_k_known, lambda_reg=lambda_regu)
        
        if graph_over_users:
            completed_matrix = completed_matrix_pre_transposition.T
        else:
            completed_matrix = completed_matrix_pre_transposition

        if normalize == "users_then_movies":
            unnormalized_completed_row = unnormalize_table(completed_matrix, mean_table_column_rows, std_table_column_rows)
            unnormalized_completed_matrix = np.clip(unnormalize_table(unnormalized_completed_row.T, mean_table_row, std_table_row).T, 0.5, 10)
        elif normalize == "movies_then_users":
            unnormalized_completed_matrix_column_transposed = unnormalize_table(completed_matrix.T, mean_table_column_rows, std_table_column_rows)
            unnormalized_completed_matrix_column = unnormalized_completed_matrix_column_transposed.T
            unnormalized_completed_matrix = np.clip(unnormalize_table(unnormalized_completed_matrix_column, mean_table_column, std_table_column), 0.5, 10)
        elif normalize == "movies":
            unnormalized_completed_matrix = np.clip(unnormalize_table(completed_matrix, mean_table_column, std_table_column), 0.5, 10)
        elif normalize == "users":
            unnormalized_completed_matrix = np.clip(unnormalize_table(completed_matrix.T, mean_table_row, std_table_row).T, 0.5, 10)
        else:
            unnormalized_completed_matrix = np.clip(completed_matrix, 0.5, 10)
            
        print(f"for lambda_regu = {lambda_regu}:")
        print(f'MSE val: {evaluate_matrix(unnormalized_completed_matrix, table_val)}')
        print(f'MSE train: {evaluate_matrix(unnormalized_completed_matrix, table)}\n')


        



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate a completed ratings table.')
    parser.add_argument("--name", type=str, default="ratings_eval.npy",
                      help="Name of the npy of the ratings table to complete")

    args = parser.parse_args()

    # Open Ratings table
    print('Ratings loading...') 
    table = np.load(args.name) ## DO NOT CHANGE THIS LINE
    print('Ratings Loaded.')

    completed_table = main(table)
    
    """# Fit the model
    print('Fitting the model...')
    mf = MatrixFactorization(table, l=0.1, mu=0.01)
    mf.fit_gradient_descent(k=20, epochs=10, lr=0.001)
    print('Model fitted.')
    table = mf.predict()"""

    # Save the completed table 
    np.save("output.npy", completed_table) ## DO NOT CHANGE THIS LINE

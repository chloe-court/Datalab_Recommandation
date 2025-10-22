import numpy as np
import generate
from mse import evaluate_matrix

def find_hyperparameters():
    # This function can be used to find the best hyperparameters for your model
    table_train = np.load("ratings_train.npy")
    table_val = np.load("ratings_test.npy")
    l_lambda_mu = [(5.0**k, 5.0**k) for k in range(1)]
    l_k = [5, 10, 20]
    l_epochs = [30, 60, 100, 200, 300]
    l_lr = [0.001]
    
    result_train = np.zeros((len(l_lambda_mu), len(l_k), len(l_epochs), len(l_lr)))
    result_val = np.zeros((len(l_lambda_mu), len(l_k), len(l_epochs), len(l_lr)))
    n_item=0
    for loop_lambda_mu, (lamda_reg, mu_reg) in enumerate(l_lambda_mu):
        for loop_k, k in enumerate(l_k):
            for loop_epochs, epochs in enumerate(l_epochs):
                for loop_lr, lr in enumerate(l_lr):
                    reconstructed = generate.main(table_train, k=k, epochs=epochs, lr=lr, lamda_reg=lamda_reg, mu_reg=mu_reg)
                    mse_val = evaluate_matrix(reconstructed, table_val)
                    mse_train = evaluate_matrix(reconstructed, table_train)
                    result_val[loop_lambda_mu, loop_k, loop_epochs, loop_lr] = mse_val
                    result_train[loop_lambda_mu, loop_k, loop_epochs, loop_lr] = mse_train
                    print(f"item numéro :{n_item} ({lamda_reg}, {mu_reg}, {k}, {epochs}, {lr})\n MSE on validation set: {mse_val}\n MSE on training set: {mse_train}\n")
                    n_item+=1
    print("best validation MSE:", np.min(result_val), 'parameters:', np.unravel_index(np.argmin(result_val), result_val.shape))
    print("best training MSE:", np.min(result_train), 'parameters:', np.unravel_index(np.argmin(result_train), result_train.shape))
    
    print(result_val)
    np.save("result_val.npy", result_val)
    np.save("result_train.npy", result_train)


def cross_validation_main(table_data):
    splits = 4
    
    split_mask = np.zeros_like(table_data, dtype=int)
    for a in range(table_data.shape[0]):
        for b in range(table_data.shape[1]):
            if not np.isnan(table_data[a, b]):
                split_mask[a, b] = np.random.randint(1, splits+1)

    mse_list = []
    for split_train_1 in range(splits):
        for split_train_2 in range(split_train_1+1, splits):
            mask_train =(split_mask == split_train_1+1) | (split_mask == split_train_2+1)
            mask_val = (split_mask != split_train_1) & (split_mask != split_train_2) & (split_mask != 0)
            
            table_train = np.full_like(table_data, np.nan)
            table_val = np.full_like(table_data, np.nan)
            
            table_train[mask_train] = table_data[mask_train]
            table_val[mask_val] = table_data[mask_val]
            
            reconstructed = generate.main(table_train)
            mse_val = evaluate_matrix(reconstructed, table_val)
            mse_list.append(mse_val)
            print(f" MSE on validation set: {mse_val}")
    print(f"Average MSE over all splits: {np.mean(mse_list)}")
    
if __name__ == "__main__":
    
    # find_hyperparameters()
    
    table_train = np.load("ratings_train.npy")
    table_val = np.load("ratings_test.npy")
    
    
    # table_train = np.load("ratings_test.npy")
    # table_val = np.load("ratings_train.npy")
    # print(table_train.shape)
    search_alpha = False
    test_special_method = False
    calculate_cross_entropy_main = True
    

    
    
    if calculate_cross_entropy_main:
        # fold1 : 
        reconstructed_1 = generate.main(table_train)
        mse_1 = evaluate_matrix(reconstructed_1, table_val)
        reconstructed_2 = generate.main(table_val)
        mse_2 = evaluate_matrix(reconstructed_2, table_train)
        
        print(f"MSE fold 1: {mse_1}; MSE fold 2: {mse_2}; MSE mean: {(mse_2+mse_1)/2}")
                
        # table_data = np.full_like(table_train, np.nan)
        # mask_train = ~np.isnan(table_train)
        # mask_val = ~np.isnan(table_val)
        # table_data[mask_train] = table_train[mask_train]
        # table_data[mask_val] = table_val[mask_val]
        # cross_validation_main(table_data)

    if test_special_method:
        normalize = 'users'
        reconstruction_ratio_k_known = .7
        threshold = 5
        lambda_reg = 3e-5
        
        for normalize in ["movies", 'none', "users", "users_then_movies", "movies_then_users", "triple_norm", "triple_norm_2", "4_norm", "4_norm_2"]:
            
            # generate.find_optimal_lambda(table_train,  normalize=normalize, method="laplacian", graph_over_users=False, reconstruction_ratio_k_known=reconstruction_ratio_k_known, threshold_graph=threshold, lambda_reg=lambda_reg)

            # reconstructed = generate.build_one_matrix(table_train,  normalize=normalize, method="laplacian", graph_over_users=False, reconstruction_ratio_k_known=reconstruction_ratio_k_known, threshold_graph=threshold, lambda_reg=lambda_reg)
            # print(f"For lambda_reg = {lambda_reg}:")
            # print(f"Mean Squared Error: on validation set: {evaluate_matrix(reconstructed, table_val)}, on training set: {evaluate_matrix(reconstructed, table_train)}")
            reconstructed = generate.build_one_matrix(table_train,  normalize=normalize, method="zero_prediction", graph_over_users=True, reconstruction_ratio_k_known=reconstruction_ratio_k_known, threshold_graph=threshold, lambda_reg=lambda_reg)
            print(f"Pour norm {normalize}:")
            print(f"MSE-f1: {evaluate_matrix(reconstructed, table_val)}")
            reconstructed = generate.build_one_matrix(table_val,  normalize=normalize, method="zero_prediction", graph_over_users=True, reconstruction_ratio_k_known=reconstruction_ratio_k_known, threshold_graph=threshold, lambda_reg=lambda_reg)
            print(f"MSE-f2: {evaluate_matrix(reconstructed, table_train)}")
            # print(f"Mean Squared Error: on validation set: {evaluate_matrix(reconstructed, table_val)}, on training set: {evaluate_matrix(reconstructed, table_train)}")

        reconstructed_1 = generate.build_one_matrix(table_train,  normalize="triple_norm", method="zero_prediction", graph_over_users=True, reconstruction_ratio_k_known=reconstruction_ratio_k_known, threshold_graph=threshold, lambda_reg=lambda_reg)
        reconstructed_2 = generate.build_one_matrix(table_train,  normalize="triple_norm_2", method="zero_prediction", graph_over_users=True, reconstruction_ratio_k_known=reconstruction_ratio_k_known, threshold_graph=threshold, lambda_reg=lambda_reg)
        print(f"Pour norm combo:")
        print(f"MSE: {evaluate_matrix(.5*(reconstructed_1+reconstructed_2), table_val)}")
        
    if search_alpha:
        reconstructed_1 = generate.build_one_matrix(table_train,  normalize="4_norm", method="zero_prediction", graph_over_users=True)
        reconstructed_2 = generate.build_one_matrix(table_train,  normalize="4_norm_2", method="zero_prediction", graph_over_users=True)
        
        n=20
        for epsilon in range(n+1):
            alpha = epsilon/n
            reconstructed = alpha*reconstructed_1 + (1-alpha)*reconstructed_2
            mse_val = evaluate_matrix(reconstructed, table_val)
            mse_train = evaluate_matrix(reconstructed, table_train)
            print(f"Mean Squared Error: on validation set: {mse_val}, on training set: {mse_train}, with alpha={alpha}")

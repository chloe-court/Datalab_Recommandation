import numpy as np

def normalize_table(M):
    '''
    Centers and normalizes each columns of the input matrix M. 
    Returns the normalized matrix, the means and the standard deviations of each column.
    '''

    M_normalized = M - np.nanmean(M, axis=0)
    M_normalized /= (np.nanstd(M, axis=0) + 1e-8)
    return M_normalized, np.nanmean(M, axis=0), np.nanstd(M, axis=0)

def unnormalize_table(M_normalized, means, stds):
    '''
    Reverts the normalization of the input matrix M_normalized using the provided means and standard deviations.
    Returns the unnormalized matrix.
    '''
    M = M_normalized * stds
    M += means
    return M

if __name__ == "__main__":
    M_0 = np.random.rand(10, 5) 
    print(M_0)

    n_M, m, s = normalize_table(M_0)
    print(n_M)
    print(unnormalize_table(n_M, m, s))

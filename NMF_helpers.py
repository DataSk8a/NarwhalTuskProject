import numpy as np
from sklearn.decomposition import NMF
from sklearn.metrics import mean_squared_error

def concatenate_matrices(X):
    A = np.asarray(X[0]).ravel()
    B = np.asarray(X[1]).ravel()
    C = np.asarray(X[2]).ravel()
    if len(X) > 3:
        D = np.asarray(X[3]).ravel()
        E = np.asarray(X[4]).ravel()
        return np.column_stack((A, B, C, D, E))

    return np.column_stack((A, B, C))


def rank_calculation(data):
    """
    Calculate the optimal rank of the specified dataframe.
    """
    # Read the data
    df = data

    # Calculate benchmark value
    benchmark = np.linalg.norm(df, ord='fro') * 0.0001

    # Iterate through various values of rank to find optimal
    rank = 3
    while True:

        # initialize the model
        model = NMF(n_components=rank, init='random', random_state=0, max_iter=500)
        W = model.fit_transform(df)
        H = model.components_
        V = W @ H

        # Calculate RMSE of original df and new V
        RMSE = np.sqrt(mean_squared_error(df, V))

        if RMSE < benchmark:
            return rank, V

        # Increment rank if RMSE isn't smaller than the benchmark
        rank += 1

    return rank

def NMF_new(optimal_rank, df):
    model = NMF(n_components=optimal_rank, init="nndsvda")
    model.fit(df)
    W = model.fit_transform(df)  # Feature matrix
    for component in model.components_:
        print(component)
        # Coefficient matrix

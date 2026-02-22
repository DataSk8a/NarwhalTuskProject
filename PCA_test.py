from starter_tusk import load_data, sample_numbers
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def flatten(xss):
    ### do we need this??
    '''
    Turns a list of lists into a NumPy array with one row
    :param xss: a list of lists
    :return: a NumPy array with one row
    '''
    return np.array([x[0] for xs in xss for x in xs])

def pca_projection(X, components):
    # Compute mean ignoring NaNs
    col_mean = np.nanmean(X, axis=0)

    # Center only valid values
    X_centered = X - col_mean

    # Replace NaN with 0 (now means no contribution)
    X_centered = np.nan_to_num(X_centered, nan=0.0)

    pca = PCA(n_components=components)
    X_pca = pca.fit_transform(X_centered)

    plt.figure(figsize=(8, 6))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.7)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA after NaN-aware Mean Centering")
    plt.axhline(0, color='grey', linewidth=0.8)
    plt.axvline(0, color='grey', linewidth=0.8)
    plt.grid(True)
    plt.show()

def PCA_projection_plot(parameter_of_interest_1, parameter_of_interest_2):
    # TODO: IMPLEMENT THIS

    data_dict = load_data()

    pca = PCA(n_components=1)

    X = flatten([(data_dict[i][parameter_of_interest_1]) for i in sample_numbers])
    Y = flatten([(data_dict[i][parameter_of_interest_2]) for i in sample_numbers])
    proj_X_Y = pca.fit(X,Y)
    explained_variance = pca.explained_variance_
    cumulative_variance = np.cumsum(explained_variance)
    plt.plot(cumulative_variance)
    plt.show()


# choose from README: a_Å, ACS_parallel_c_nm, ACS_perpendicular_c_nm, c_Å,
#                     Ca_K, scale, Sr_K, texture, (volume_Å^3), Zn_K

# PCA_projection_plot(parameter_of_interest_1 = "Zn_K", parameter_of_interest_2="Sr_K")
sample_names = ['a_Å', 'ACS_parallel_c_nm', 'ACS_perpendicular_c_nm', 'c_Å', 'Ca_K', 'scale', 'Sr_K', 'texture', 'Zn_K']
data_dict = load_data()
X = np.array([(data_dict[idx]['Zn_K']) for idx in sample_numbers])
pca_projection(X, 3)

# TODO: compare dentine / cementum, compare populations in dentine
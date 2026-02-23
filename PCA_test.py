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

def centered_data_nan_to_zero(parameter_of_interest):
    '''

    :param parameter_of_interest: a string from README values
    :return: the centered data set as a matrix
    '''

    # Compute mean ignoring NaNs
    col_mean = np.nanmean(X, axis=0)

    # Center values (NaN's remain NaN)
    X_centered = X - col_mean

    # Replace NaN with 0 (now 0 means no contribution)
    return np.nan_to_num(X_centered, nan=0.0)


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
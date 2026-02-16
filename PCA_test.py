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

def PCA_projection_plot(parameter_of_interest_1, parameter_of_interest_2):
    # TODO: IMPLEMENT THIS

    data_dict = load_data()

    pca = PCA(n_components=1)

    X = flatten([(data_dict[i][parameter_of_interest_1]) for i in sample_numbers])
    Y = flatten([(data_dict[i][parameter_of_interest_2]) for i in sample_numbers])
    proj_X_Y = pca.fit(np.nanmean(X), np.nanmean(Y))


# choose from README: a_Å, ACS_parallel_c_nm, ACS_perpendicular_c_nm, c_Å,
#                     Ca_K, scale, Sr_K, texture, (volume_Å^3), Zn_K
PCA_projection_plot(parameter_of_interest_1 = "Zn_K", parameter_of_interest_2="Sr_K")

# TODO: compare dentine / cementum, compare populations in dentine
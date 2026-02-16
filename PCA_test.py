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

def PCA_projection_plot(parameter_of_interest):
    # TODO: IMPLEMENT THIS

    data_dict = load_data()

    # Connect all samples to a single, continuous list:
    pca = PCA(n_components=1)

    proj_Zn_K = [pca.transform(data_dict[i][parameter_of_interest], 1) for i in sample_numbers]

    # y = flatten(proj_Zn_K)  # turns data into 1D list
    # x = np.arange(len(y))  # evenly distributed x-vals of required length

    plt.plot(x, y)
    plt.show()

# choose from README: a_Å, ACS_parallel_c_nm, ACS_perpendicular_c_nm, c_Å,
#                     Ca_K, scale, Sr_K, texture, (volume_Å^3), Zn_K
PCA_projection_plot(parameter_of_interest = "texture")

# TODO: compare dentine / cementum, compare populations in dentine
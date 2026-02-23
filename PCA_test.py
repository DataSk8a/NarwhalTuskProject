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

def centered_data_nan_to_zero(index, parameter_of_interest):
    '''
    :param parameter_of_interest: a string from README values
    :param index: the section to look at
    :return: the centered data set as a matrix
    '''

    data_dict = load_data()
    X = np.array(data_dict[index][parameter_of_interest])
    # Compute mean ignoring NaNs
    col_mean = np.nanmean(X, axis=0)

    # Center values (NaN's remain NaN)
    X_centered = X - col_mean

    # Replace NaN with 0 (now 0 means no contribution)
    return np.nan_to_num(X_centered, nan=0.0)


def PCA_projection_plot(parameter_of_interest_1, parameter_of_interest_2):
    # TODO: IMPLEMENT THIS
    pass


# choose from README: a_Å, ACS_parallel_c_nm, ACS_perpendicular_c_nm, c_Å,
#                     Ca_K, scale, Sr_K, texture, (volume_Å^3), Zn_K, dentin_mask, cementum_mask

##  scrontium and zinc should be careful with substituting with zero


dat = centered_data_nan_to_zero(1, parameter_of_interest='Ca_K')
fig, ax = plt.subplots()

im = ax.matshow(dat, cmap = "nipy_spectral", vmin=0, vmax=1000)
fig.colorbar(im)
plt.show()
# TODO: compare dentine / cementum, compare populations in dentine
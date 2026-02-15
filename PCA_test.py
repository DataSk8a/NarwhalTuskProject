from starter_tusk import load_data, sample_numbers
import numpy as np
import matplotlib.pyplot as plt
# TODO: IMPLEMENT SCIKIT PCA INSTEAD OF FUNCTION BELOW

def flatten(xss):
    '''
    Turns a list of lists into a NumPy array with one row
    :param xss: a list of lists
    :return: a NumPy array with one row
    '''
    return np.array([x[0] for xs in xss for x in xs])

def pca_projection(data, components):
    '''
    Purpose: return the data projected onto the top principal components.
    :param data: NumPy array of shape (N samples, D features)
    :param components: int in [1,D] - number of components to keep
    :return: NumPy array of shape (N samples, D components) - the projected data (same sample order)
    '''
    ############################# TODO: change method to handle NaN's?
    data = np.nan_to_num(data) ## makes sure we don't get NaN errors
    X = data - np.mean(data, axis = 0)
    cov = np.cov(X, rowvar = False)
    eigvals, eigvecs, = np.linalg.eigh(cov)

    # largest lambda first
    idx = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, idx]

    W = eigvecs[:, :components]

    return X @ W

# choose from README: a_Å, ACS_parallel_c_nm, ACS_perpendicular_c_nm, c_Å,
#                     Ca_K, scale, Sr_K, texture, (volume_Å^3), Zn_K
parameter_of_interest = "Sr_K"

data_dict = load_data()

# Connect all samples to a single, continuous list:
proj_Zn_K = [pca_projection(data_dict[i][parameter_of_interest],1) for i in sample_numbers]

# print(proj_Zn_K) # sanity check


y = flatten(proj_Zn_K) # turns data into 1D list
x = np.arange(len(y))  # evenly distributed x-vals of required length

# print(y) # sanity check

plt.plot(x,y)
plt.show()
from helper_functions import *
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from matplotlib.colors import LogNorm

# data_conc = load_data_as_one()
# data = load_data()
def NaNs_to_mean(X):
    '''

    :param index: index of the sample
    :param parameter_of_interest: the parameter of interest as a string
    :return: the data set where nans are substituted by the mean
    '''

    # Replace NaNs with means
    col_mean = np.nanmean(X, axis=0)

    idxs = np.where(np.isnan(X))
    X[idxs] = np.take(col_mean, idxs[1])

    return X

def PCA_full(n_samples = 12):

    pca = PCA(n_components=5)

    key = "Sr_K"
    for i in range(len(data_conc)):
        X = NaNs_to_mean(np.array(data_conc[key][i]))
        pca.fit(X)
        plt.scatter(X)
        plt.show()


def PCA_projection_plot(data, parameter_of_interest_1, parameter_of_interest_2, idx_list, cmap = "viridis"):
    '''
    :param parameter_of_interest_1: string containing param1
    :param parameter_of_interest_2: string containing param2
    :param idx_list: the indexes of the samples to plot
    :return: prints a PCA_projection plot and prints explained variance ratio
    '''
    n_samples = len(idx_list)

    # setting up the plot
    ncols = min(3, n_samples)
    nrows = int(np.ceil(n_samples / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).reshape(-1)  # flatten in case of single row/column

    for i, idx in enumerate(idx_list):
        X1 = data[idx][parameter_of_interest_1]
        X2 = data[idx][parameter_of_interest_2]
        X1 = NaNs_to_mean(X1)
        X2 = NaNs_to_mean(X2)

        flat1 = X1.flatten()
        flat2 = X2.flatten()

        X = np.column_stack((flat1, flat2))

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)

        # this part is for the density coloring
        h = axes[i].hist2d(
            X_pca[:, 0], X_pca[:, 1],
            bins=100,
            cmap='viridis',
            norm=LogNorm()  # log scale handles sparse vs dense regions better
        )
        plt.colorbar(h[3], ax=axes[i], label='Point count')

        axes[i].set_title(
            f"Sample {idx}: {parameter_of_interest_1} and {parameter_of_interest_2}\nExplainedVarianceRatio: "
            f"{pca.explained_variance_ratio_[0]:.2f}, {pca.explained_variance_ratio_[1]:.2f}")
        axes[i].set_xlabel("PC1")
        axes[i].set_ylabel("PC2")

    # hide unused plots
    for j in range(len(idx_list), len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()

# choose from README:
# a_Å, ACS_parallel_c_nm, ACS_perpendicular_c_nm, c_Å, Ca_K,
# scale, Sr_K, texture, (volume_Å^3), Zn_K, dentin_mask, cementum_mask

# choose from index:
# 1, 2, 4, 5, 7, 9, 11, 13, 14, 15, 16, 18
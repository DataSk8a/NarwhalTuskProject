'''
This file contains plotting functions for the PCA part of the project.
Interesting groups of data to use:
a_Å, ACS_parallel_c_nm, ACS_perpendicular_c_nm, c_Å, Ca_K,
scale, Sr_K, texture, (volume_Å^3), Zn_K, dentin_mask, cementum_mask

choose from sample indexes:
1, 2, 4, 5, 7, 9, 11, 13, 14, 15, 16, 18
'''

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from matplotlib.colors import LogNorm
from helper_functions import treat_nans



def PCA_projection_plot(data, parameters, idx_list):
    '''
    :param data: data dictionary
    :param parameters: list of feature names as such: ["Sr_K", "scale", "Ca_K"]
    :param idx_list: indexes of samples as given by sample_numbers
    :return: pca_objects as a dictionary indexed by sample
    '''
    ### setup the plot
    n_samples = len(idx_list)
    ncols = min(3, n_samples)
    nrows = int(np.ceil(n_samples / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).reshape(-1)

    #setup dictionary to save the PCA objects
    pca_objects = {}

    # run through every sample to do a PCA plot
    for i, idx in enumerate(idx_list):

        feature_arrays = []
        for param in parameters:
            # each parameter is treated for NaN values, and flattened
            dat = np.array(data[idx][param], dtype = float)
            col = treat_nans(dat).flatten()
            # feature_arrays contains each feature in a row for later
            feature_arrays.append(col)

        # stack features column-wise to do PCA
        X = np.column_stack(feature_arrays)

        zero_mask = (X == 0).all(axis = 1)
        for col_idx in range(X.shape[1]):
            col_median = np.median(X[~zero_mask, col_idx])  # median of non-zero pixels only
            X[zero_mask, col_idx] = col_median

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)


        # this part of the code is all about plotting. We create 100 bins,
        # so that we can check the axes and plot according to density, This gives a density plot
        # but runs way faster than a precise plot which calculates density for each point.
        h = axes[i].hist2d(
            X_pca[:, 0], X_pca[:, 1],
            bins=100,
            cmap='viridis',
            norm=LogNorm()
        )
        plt.colorbar(h[3], ax=axes[i], label='Point count')
        axes[i].set_title(
            f"Sample {idx}\nEV Ratio PC1: {pca.explained_variance_ratio_[0]:.2f}, "
            f"PC2: {pca.explained_variance_ratio_[1]:.2f}"
        )
        axes[i].set_xlabel("PC1")
        axes[i].set_ylabel("PC2")
        # save the pca components so we can save them for later
        pca_objects[idx] = pca

    for j in range(len(idx_list), len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()
    return pca_objects


def plot_contributions(pca, parameters):
    '''
    Plots the contributions/loadings of each feature in the first two principal components.
    :param pca: the returned value from PCA_projection_plot
    :param parameters: the same list of parameters as from PCA_projection_plot
    :return: None, plots a contribution graph of the parameters.
    '''
    loadings = pca.components_  # shape: (n_components, n_features)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for pc_idx, ax in enumerate(axes): # pc_idx goes from 1->2 since we are interested in PC1, PC2
        # bar plot with all parameters and the loadings from each component
        ax.bar(parameters, loadings[pc_idx], color='blue', edgecolor='black') # uses the PC's to do a loadings bar-plot
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_title(f"PC{pc_idx + 1} Contributions  (EV: {pca.explained_variance_ratio_[pc_idx]:.2f})")
        ax.set_xlabel("Feature")
        ax.set_ylabel("Contribution")
        ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.show()


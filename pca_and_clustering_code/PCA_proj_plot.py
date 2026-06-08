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

def scree_plot(data, parameters, idx):
    feature_arrays = [NaNs_to_mean(np.array(data[idx][p])).flatten() for p in parameters]
    X = np.column_stack(feature_arrays)
    X_scaled = StandardScaler().fit_transform(X)

    pca = PCA(n_components=len(parameters))
    pca.fit(X_scaled)

    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(parameters) + 1),
             np.cumsum(pca.explained_variance_ratio_), marker='o')
    plt.axhline(0.9, color='red', linestyle='--', label='90% threshold')
    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.title(f"Scree Plot — Sample {idx}")
    plt.legend()
    plt.tight_layout()
    plt.show()

def PCA_projection_plot(data, parameters, idx_list):
    '''
    :param data: data dictionary
    :param parameters: list of feature names as such: ["Sr_K", "scale", "Ca_K"]
    :param idx_list: indexes of samples as given by sample_numbers
    '''
    n_samples = len(idx_list)
    ncols = min(3, n_samples)
    nrows = int(np.ceil(n_samples / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).reshape(-1)
    pca_objects = {}
    for i, idx in enumerate(idx_list):

        feature_arrays = []
        for param in parameters:
            col = NaNs_to_mean(np.array(data[idx][param])).flatten()
            feature_arrays.append(col)

        X = np.column_stack(feature_arrays)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)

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
        pca_objects[idx] = pca

    for j in range(len(idx_list), len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()
    return pca_objects


def plot_contributions(pca, parameters):
    loadings = pca.components_  # shape: (n_components, n_features)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for pc_idx, ax in enumerate(axes):
        ax.bar(parameters, loadings[pc_idx], color='blue', edgecolor='black')
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_title(f"PC{pc_idx + 1} Contributions  (EV: {pca.explained_variance_ratio_[pc_idx]:.2f})")
        ax.set_xlabel("Feature")
        ax.set_ylabel("Contribution")
        ax.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.show()


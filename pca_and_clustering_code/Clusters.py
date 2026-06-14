from sklearn.decomposition import PCA
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def PCA_cluster_srk_scale_znk(idx, data):
    '''PCA and K-Means clustering function for strontium, scale, and zinc'''
    idx = idx

    x1 = data[idx]["Sr_K"]
    x2 = data[idx]["scale"]
    x3 = data[idx]["Zn_K"]

    mask = ~np.isnan(x1)

    H, W = x1.shape
    y, x = np.indices((H, W))

    coords = np.column_stack((x[mask], y[mask]))

    pca = PCA(n_components=2)
    pca.fit(coords)
    '''performs PCA with 2 components'''

    direction = pca.components_[0]
    dx, dy = direction

    x_centered = x - np.mean(x[mask])
    y_centered = y - np.mean(y[mask])
    '''center the coordinates with its mean value'''

    distance = x_centered*dx + y_centered*dy
    distance = distance - np.nanmin(distance)
    '''shift distances'''

    X = np.column_stack((
        x1.flatten(),
        x2.flatten(),
        x3.flatten(),
        distance.flatten()
    ))
    '''stacking the three features and the PCA'''

    valid_mask = ~np.isnan(X).any(axis=1)
    X_clean = X[valid_mask]
    '''remove missing values'''

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    '''standardize values'''

    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    '''perform K-means clustering and then assign each pixel to one of the clusters'''

    cluster_map = np.full(x1.size, np.nan)
    cluster_map[valid_mask] = labels
    '''insert cluster labels into cluster map'''
    cluster_map = cluster_map.reshape(x1.shape)
    '''reshape back to it's original shape'''

    plt.imshow(cluster_map)
    plt.colorbar()
    plt.title("Clusters along PCA growth axis")
    plt.show()

def clustering_K_means_feature_with_scale(idx, data, feature = "Zn_K"):
    '''K-Means clustering using a selected feature with the feature *scale*'''
    idx = idx

    x1 = data[idx][feature]
    x2 = data[idx]["scale"]

    mask = ~np.isnan(x1)

    H, W = x1.shape
    y, x = np.indices((H, W))

    coords = np.column_stack((x[mask], y[mask]))

    X = np.column_stack((
        x1.flatten(),
        x2.flatten(),
    ))
    '''stack and '''

    mask = ~np.isnan(X).any(axis=1)
    '''remove missing values'''
    X_clean = X[mask]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    '''standardize values'''

    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    '''perform K-means clustering and then assign each pixel to one of the clusters'''

    cluster_map = np.full(x1.size, np.nan)
    cluster_map[mask] = labels
    '''insert cluster labels into cluster map'''
    cluster_map = cluster_map.reshape(x1.shape)
    '''reshape back to it's original shape'''

    plt.imshow(cluster_map, cmap="inferno")
    plt.colorbar()
    plt.title("Cluster Map")
    plt.show()
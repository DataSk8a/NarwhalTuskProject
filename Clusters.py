from sklearn.decomposition import PCA
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def PCA_cluster_srk_scale_znk(idx, data):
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

    direction = pca.components_[0]
    dx, dy = direction

    x_centered = x - np.mean(x[mask])
    y_centered = y - np.mean(y[mask])

    distance = x_centered*dx + y_centered*dy
    distance = distance - np.nanmin(distance)

    X = np.column_stack((
        x1.flatten(),
        x2.flatten(),
        x3.flatten(),
        #distance.flatten()
    ))

    valid_mask = ~np.isnan(X).any(axis=1)
    X_clean = X[valid_mask]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)

    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(X_scaled)

    cluster_map = np.full(x1.size, np.nan)
    cluster_map[valid_mask] = labels
    cluster_map = cluster_map.reshape(x1.shape)

    plt.imshow(cluster_map)
    plt.colorbar()
    plt.title("Clusters along PCA growth axis")
    plt.show()



def clustering_K_means_feature_with_scale(idx, data, feature = "Zn_K"):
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

    mask = ~np.isnan(X).any(axis=1)
    X_clean = X[mask]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)

    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(X_scaled)

    cluster_map = np.full(x1.size, np.nan)
    cluster_map[mask] = labels
    cluster_map = cluster_map.reshape(x1.shape)

    plt.imshow(cluster_map, cmap="inferno")
    plt.colorbar()
    plt.title("Cluster Map")
    plt.show()
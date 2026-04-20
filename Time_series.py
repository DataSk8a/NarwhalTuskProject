import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from IPython.display import HTML

from starter_tusk import sample_numbers

from NMF_helpers import concatenate_matrices
from treat_nans import treat_nans
from starter_tusk import sample_numbers, load_data
from sklearn.decomposition import NMF


data = load_data()

idx = 14

GROUPZERO = concatenate_matrices([treat_nans(data[idx]["a_Å"]),
                                  treat_nans(data[idx]["c_Å"]),
                                  treat_nans(data[idx]["ACS_parallel_c_nm"]),
                                  treat_nans(data[idx]["ACS_perpendicular_c_nm"]),
                                  treat_nans(data[idx]["texture"])])

# GROUPONE = [treat_nans(data[idx]["Sr_K"]), treat_nans(data[idx]["Zn_K"]),treat_nans(data[idx]["a_Å"])]
# V1 = concatenate_matrices(GROUPONE)

def NMF_new(df):
    model = NMF(n_components=3, init="nndsvda")
    model.fit(df)
    W = model.fit_transform(df)
    H = model.components_
    V = np.dot(W, H)
    return V, W, H

v_0, w_0, h_0 = NMF_new(V0)
# v_1, w_1, h_1 = NMF_new(V1)


# Spatial maps from W (for GROUPZERO and GROUPONE)

def plot_w_maps(w, reference_shape, title_prefix):
    h, w_img = reference_shape
    n_pixels = h * w_img
    k = w.shape[1]

    # V is built from flattened images, so row i in W maps to pixel i
    fig, axes = plt.subplots(1, k, figsize=(4 * k, 4))
    if k == 1:
        axes = [axes]

    for c in range(k):
        comp_map = w[:, c].reshape(h, w_img)
        im = axes[c].imshow(comp_map, cmap="inferno")
        axes[c].set_title(f"{title_prefix} - Component {c}")
        axes[c].axis("off")
        plt.colorbar(im, ax=axes[c], fraction=0.046)

    plt.tight_layout()
    plt.show()


ref_shape = treat_nans(data[idx]["a_Å"]).shape

plot_w_maps(w_0, ref_shape, "GROUPZERO")
plot_w_maps(w_1, ref_shape, "GROUPONE")

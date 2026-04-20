import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from starter_tusk import load_data, sample_numbers
from treat_nans import treat_nans
from NMF_helpers import concatenate_matrices
from sklearn.decomposition import NMF

data = load_data()

# feature_names = ["a_Å", "c_Å", "ACS_parallel_c_nm", "ACS_perpendicular_c_nm", "texture"] # edit this
feature_names = ["a_Å", "ACS_parallel_c_nm", "ACS_perpendicular_c_nm", "c_Å", "Ca_K", "scale", "Sr_K", "texture",
                "volume_Å^3", "Zn_K"]

def NMF_new(df):
    model = NMF(n_components=3, init="nndsvda")
    model.fit(df)
    W = model.fit_transform(df)
    H = model.components_
    V = np.dot(W, H)
    return V, W, H



# print(f"\n{"Feature Group interpretation"}")
# for c in range(H.shape[0]):
#     print(f"\nComponent {c} (% contribution):")
#     order = np.argsort(H_pct[c])[::-1]
#     for index in order:
#         print(f"  {feature_names[index]}: {H_pct[c, idx]:.1f}%")

n_components = 3
fig, axes = plt.subplots(1, n_components, figsize=(4 * n_components, 4))


def animate(frame):
    for ax in axes:
        ax.clear()

    GROUP = concatenate_matrices([treat_nans(data[frame][name]) for name in feature_names])
    V, W, H = NMF_new(GROUP)

    H = np.asarray(H, dtype=float)
    row_sums = H.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    H_pct = 100.0 * H / row_sums

    for c in range(n_components):
        order = np.argsort(H_pct[c])[::-1]
        labels = [feature_names[i] for i in order]
        values = H_pct[c, order]
        axes[c].bar(range(len(values)), values, color = ["#d29cff", "#FF9CFA", "#FF9CC9","#C9FF9C", "#9CFFD2"])
        axes[c].set_xticks(range(len(values)))
        axes[c].set_xticklabels(labels, rotation=45, ha="right")
        axes[c].set_ylabel("Contribution (%)")
        axes[c].set_title(f"Component {c}")
    fig.suptitle(f"Sample {frame}")


anim = animation.FuncAnimation(fig, animate, frames = sample_numbers, interval = 500)
plt.show()

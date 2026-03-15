import numpy as np
from sklearn.decomposition import NMF
from sklearn.preprocessing import MinMaxScaler
from starter_tusk import load_data
from plotsnippet import plot_snippet

data = load_data()

# choose sample nr
sample_nr = 9

sample = data[sample_nr]


# 2. Load variables
variables = {
    "scale": sample["scale"],
    "Sr_K": sample["Sr_K"],
    "Zn_K": sample["Zn_K"],
    "Ca_K": sample["Ca_K"],
    # "a_Å": sample["a_Å"],
}

# tissue mask: 0 = cementum, 1 = dentin
tissue_mask = sample["dentin_mask"]



# Compute distance to boundary

# distance inside dentin
# dist_dentin = distance_transform_edt(tissue_mask == 1)
#
# # distance inside cementum
# dist_cementum = distance_transform_edt(tissue_mask == 0)
#
# # signed distance (boundary ≈ 0)
# distance_to_boundary = dist_dentin - dist_cementum


# Build valid mask
valid_mask = np.ones_like(tissue_mask, dtype=bool)

for arr in variables.values():
    valid_mask &= ~np.isnan(arr)


# Stack variables
stack_list = []

for name, arr in variables.items():
    stack_list.append(arr[valid_mask])

# add spatial feature
# stack_list.append(distance_to_boundary[valid_mask])

X = np.stack(stack_list, axis=1)

feature_names = list(variables.keys()) + ["distance_boundary"]

print("Matrix shape:", X.shape)

# Normalize variables
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)


# Run NMF
k = len(variables.keys())

nmf = NMF(
    n_components=k,
    init="nndsvda",
    max_iter=500,
    random_state=0
)

W = nmf.fit_transform(X_scaled)
H = nmf.components_


# 8. Inspect component signatures
for i, comp in enumerate(H):

    print(f"\nComponent {i}")

    for fname, val in zip(feature_names, comp):
        print(f"{fname}: {val:.3f}")


# 9. Reconstruct spatial maps
component_maps = []

for c in range(k):

    comp_map = np.full(tissue_mask.shape, np.nan)
    comp_map[valid_mask] = W[:, c]

    component_maps.append(comp_map)


# 10. Compare dentin vs cementum
for c in range(k):

    comp_vals = component_maps[c][valid_mask]

    dentin_vals = comp_vals[tissue_mask[valid_mask] == 1]
    cementum_vals = comp_vals[tissue_mask[valid_mask] == 0]

    print(f"\nComponent {c}")
    print("Mean dentin:", np.mean(dentin_vals))
    print("Mean cementum:", np.mean(cementum_vals))


# 11. Reconstruction error

print("\nReconstruction error:", nmf.reconstruction_err_)


dentin = data[sample_nr]["dentin_mask"]
for i, cmap in enumerate(component_maps):
    plot_snippet(cmap, "bone", dentin)
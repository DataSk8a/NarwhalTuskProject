import numpy as np
from sklearn.decomposition import NMF
from sklearn.preprocessing import MinMaxScaler
from starter_tusk import load_data
import matplotlib.pyplot as plt

data = load_data()

# CHANGE THIS:
sample_nr = 16

sample = data[sample_nr]

# CHANGE THIS:
variables = {
    # GROUP ZERO: a_Å, c_Å, ACS_parallel, ACS_perpendicular, texture
    "a_Å": sample["a_Å"],
    "c_Å": sample["c_Å"],
    "ACS_parallel_c_nm": sample["ACS_parallel_c_nm"],
    "ACS_perpendicular_c_nm": sample["ACS_perpendicular_c_nm"],
    "texture": sample["texture"],
    # GROUP ONE: Sr_K, Zn_K, a_Å
    # "Sr_K": sample["Sr_K"],
    # "Zn_K": sample["Zn_K"],
    # "a_Å": sample["a_Å"],
    # Compute distance to boundary? #
}

dentin_mask = sample["dentin_mask"]


valid_mask = np.ones_like(dentin_mask, dtype=bool)
for arr in variables.values():
    valid_mask &= ~np.isnan(arr)

stack_list = []
for name, arr in variables.items():
    stack_list.append(arr[valid_mask])

X = np.stack(stack_list, axis=1)

feature_names = list(variables.keys())

# print("Matrix shape:", X.shape)

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X) # Normalize values

k = len(variables.keys())

nmf = NMF(
    n_components=k,
    init="nndsvda",
    max_iter=500,
    random_state=0
)

W = nmf.fit_transform(X_scaled)
H = nmf.components_

# then V original matrix can be approximated using W*H

for i, comp in enumerate(H):
    # print the component structures from H
    print(f"\nComponent {i}")
    for fname, val in zip(feature_names, comp):
        print(f"{fname}: {val:.3f}")


component_maps = []

for c in range(k):
    #mapping the components from H
    comp_map = np.full(dentin_mask.shape, np.nan)
    comp_map[valid_mask] = W[:, c]

    component_maps.append(comp_map)

for c in range(k):
    # cementum vs dentin
    comp_vals = component_maps[c][valid_mask]

    dentin_vals = comp_vals[dentin_mask[valid_mask] == 1]
    cementum_vals = comp_vals[dentin_mask[valid_mask] == 0]

    print(f"\nComponent {c}")
    print("Mean dentin:", np.mean(dentin_vals))
    print("Mean cementum:", np.mean(cementum_vals))

print("\nReconstruction error:", nmf.reconstruction_err_)


####################################################################
dentin = data[sample_nr]["dentin_mask"]
k = len(component_maps)

cols = 3
rows = int(np.ceil(k/cols))

fig, axes = plt.subplots(rows, cols, figsize=(12, 4*rows))
axes = axes.flatten()

for i, cmap in enumerate(component_maps):

    im = axes[i].imshow(cmap, cmap="inferno")
    axes[i].contour(dentin, levels=[0.5], colors="cyan", linewidths=1)

    axes[i].set_title(f"Component {i}")
    axes[i].axis("off")

for j in range(i+1, len(axes)):
    axes[j].axis("off")

fig.suptitle("Spatial distribution of NMF components", fontsize=16)
plt.tight_layout()
plt.show()


#######################################################################
### interpret these in the way that overlapping peaks mean that the component is shared across dentin and cementum, and seperated peaks show where it is more dense.

dentin = data[sample_nr]["dentin_mask"]
valid = ~np.isnan(component_maps[0])

for i, cmap in enumerate(component_maps):

    comp_vals = cmap[valid]

    dentin_vals = comp_vals[dentin[valid] == 1]
    cementum_vals = comp_vals[dentin[valid] == 0]

    plt.figure(figsize=(6,4))

    plt.hist(dentin_vals, bins=40, alpha=0.6, density=True, label="Dentin")
    plt.hist(cementum_vals, bins=40, alpha=0.6, density=True, label="Cementum")

    plt.title(f"Component {i} intensity distribution")
    plt.xlabel("Component weight")
    plt.ylabel("Density")

    plt.legend()
    plt.tight_layout()
    plt.show()
##########################################################################
### compare to an original scan
# CHANGE THIS:
name = "a_Å"
scan = data[sample_nr][name]
################################
dentin = data[sample_nr]["dentin_mask"]

for i, cmap in enumerate(component_maps):

    fig, axes = plt.subplots(1,2, figsize=(10,4))

    # Original scan
    axes[0].imshow(scan, cmap="inferno")
    axes[0].contour(dentin, levels=[0.5], colors="cyan", linewidths=1)
    axes[0].set_title(f"{name} Structure")
    axes[0].axis("off")

    # NMF component
    im = axes[1].imshow(cmap, cmap="inferno")
    axes[1].contour(dentin, levels=[0.5], colors="cyan", linewidths=1)
    axes[1].set_title(f"NMF Component {i}")
    axes[1].axis("off")

    plt.colorbar(im, ax=axes[1], fraction=0.046)

    plt.suptitle(f"Structural comparison – Component {i}", fontsize=14)

    plt.tight_layout()
    plt.show()
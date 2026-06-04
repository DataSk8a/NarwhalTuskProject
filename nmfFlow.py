import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import NMF
from sklearn.preprocessing import MinMaxScaler

from helper_functions import *
from NMF_helpers import concatenate_matrices


DATA = load_data()


def build_pixel_mask(sample, include_cementum):
    """Include all pixels or exclude the cementum mask."""
    cementum_mask = sample["cementum_mask"].astype(bool)
    return np.ones_like(cementum_mask, dtype=bool) if include_cementum else ~cementum_mask


def prepare_feature_stack(sample, feature_list, include_cementum):
    """Treat NaNs, apply the pixel mask, and build the NMF input matrix."""
    treated_features = []
    pixel_mask = build_pixel_mask(sample, include_cementum)
    for feature_name in feature_list:
        feature = np.asarray(sample[feature_name], dtype=float)
        treated_feature = treat_nans(feature)
        treated_features.append(treated_feature[pixel_mask])

    X = concatenate_matrices(treated_features)
    if X.shape[1] != len(feature_list):
        raise ValueError(
            f"Expected {len(feature_list)} feature columns, but built {X.shape[1]}."
        )
    return X, pixel_mask


def build_component_maps(weights, pixel_mask, image_shape):
    """Map the NMF weights back to the original image grid."""
    component_maps = []
    for component_idx in range(weights.shape[1]):
        component_map = np.full(image_shape, np.nan)
        component_map[pixel_mask] = weights[:, component_idx]
        component_maps.append(component_map)
    return component_maps


def run_nmf_flow(
    sample_index,
    feature_list,
    n_components,
    include_cementum,
    random_state=0
):
    """Run the NMF workflow for one sample."""
    sample = DATA[sample_index]
    X, pixel_mask = prepare_feature_stack(sample, feature_list, include_cementum)
    scaler = MinMaxScaler()
    X_model = scaler.fit_transform(X)

    model = NMF(
        n_components=n_components,
        init="nndsvda",
        max_iter=2000,
        random_state=random_state
    )

    W = model.fit_transform(X_model)
    H = model.components_
    component_maps = build_component_maps(W, pixel_mask, sample[feature_list[0]].shape)
    relative_error = model.reconstruction_err_ / np.linalg.norm(X_model)

    return {
        "sample_index": sample_index,
        "feature_list": list(feature_list),
        "n_components": n_components,
        "include_cementum": include_cementum,
        "sample": sample,
        "X": X,
        "X_model": X_model,
        "scaler": scaler,
        "W": W,
        "H": H,
        "pixel_mask": pixel_mask,
        "component_maps": component_maps,
        "reconstruction_error": model.reconstruction_err_,
        "relative_reconstruction_error": relative_error,
        "reconstructed_energy_fraction": 1 - relative_error**2,
        "n_iter": model.n_iter_,
    }


def print_nmf_summary(results):
    """Print the main numeric output from the NMF run."""
    print("NMF setup")
    print(f"sample_index      : {results['sample_index']}")
    print(f"feature_list      : {results['feature_list']}")
    print(f"n_components      : {results['n_components']}")
    print(f"include_cementum  : {results['include_cementum']}")
    print(f"reconstruction_err: {results['reconstruction_error']:.6f}")
    print(f"relative_error    : {results['relative_reconstruction_error']:.2%}")
    print(f"energy_rebuilt    : {results['reconstructed_energy_fraction']:.2%}")
    print(f"iterations        : {results['n_iter']}")

    print("\nComponent loadings")
    for component_idx, component_values in enumerate(results["H"]):
        print(f"\nComponent {component_idx}")
        for feature_name, value in zip(results["feature_list"], component_values):
            print(f"  {feature_name:<24} {value:.3f}")


def plot_component_maps(results):
    """Plot the spatial distribution of the NMF components."""
    sample = results["sample"]
    component_maps = results["component_maps"]
    dentin_mask = sample["dentin_mask"].astype(bool)

    n_components = len(component_maps)
    if n_components == 1:
        cols = 1
    elif n_components <= 4:
        cols = 2
    else:
        cols = 3

    rows = int(np.ceil(n_components / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.atleast_1d(axes).ravel()

    for idx, component_map in enumerate(component_maps):
        im = axes[idx].imshow(component_map, cmap="inferno")
        axes[idx].contour(dentin_mask, levels=[0.5], colors="cyan", linewidths=1)
        axes[idx].set_title(f"Component {idx}")
        axes[idx].axis("off")
        plt.colorbar(im, ax=axes[idx], fraction=0.046)

    for idx in range(n_components, len(axes)):
        axes[idx].axis("off")

    fig.suptitle("Spatial distribution of NMF components", fontsize=16)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    results = run_nmf_flow(
        sample_index=16,
        feature_list=["Sr_K", "Zn_K", "a_Å", "c_Å", "Ca_K", "scale"],
        n_components=3,
        include_cementum=False,
    )
    print_nmf_summary(results)
    plot_component_maps(results)

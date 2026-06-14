from pathlib import Path
import sys

from sklearn.decomposition import NMF
from sklearn.preprocessing import MinMaxScaler

# Ensure the repository root is on sys.path so helper_functions can be imported
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from helper_functions import *
from nmf_code.NMF_helpers import concatenate_matrices


# Load the full dataset once at module import time so the run function can index into it.
DATA = load_data()


def build_pixel_mask(sample, include_cementum):
    """Return a boolean mask of pixels to include in NMF.

    Args:
        sample: A dict-like sample containing the "cementum_mask" array.
        include_cementum: If True, keep every pixel. If False, exclude pixels
            that belong to cementum.

    Returns:
        A boolean array the same shape as sample["cementum_mask"]. True values
        mark pixels that should be included in downstream NMF processing.
    """
    cementum_mask = sample["cementum_mask"].astype(bool)

    # If we want cementum included, return an all-True mask.
    # Otherwise, invert the cementum mask to exclude those pixels.
    return np.ones_like(cementum_mask, dtype=bool) if include_cementum else ~cementum_mask


def prepare_feature_stack(sample, feature_list, include_cementum):
    """Build the feature matrix X for one sample and the corresponding pixel mask.

    Steps:
    1. Create a pixel mask that determines which pixels are used.
    2. Extract each requested feature array from the sample.
    3. Convert feature values to float and use treatnans to handle any NaN values.
    4. Flatten each feature array to a 1D vector using only selected pixels.
    5. Concatenate selected feature columns into a matrix X.

    Args:
        sample: A single sample dict containing per-pixel features and masks.
        feature_list: Ordered list of feature names to include as columns in X.
        include_cementum: Whether to keep cementum pixels in the NMF input.

    Returns:
        X: A 2D array with shape (n_selected_pixels, n_features).
        pixel_mask: A boolean mask over the original image shape.
    """
    treated_features = []
    pixel_mask = build_pixel_mask(sample, include_cementum)

    for feature_name in feature_list:
        feature = np.asarray(sample[feature_name], dtype=float)

        # Replace NaN values so NMF receives only finite input values.
        treated_feature = treat_nans(feature)

        # Use only pixels selected by the mask.
        # treated_feature[pixel_mask] has shape (n_selected_pixels,).
        treated_features.append(treated_feature[pixel_mask])

    X = concatenate_matrices(treated_features)
    # X shape: (n_selected_pixels, n_features)

    # Validate the feature dimension before returning.
    if X.shape[1] != len(feature_list):
        raise ValueError(
            f"{len(feature_list)} feature columns, but built {X.shape[1]}."
        )

    return X, pixel_mask


def build_component_maps(weights, pixel_mask, image_shape):
    """Reconstruct each NMF component as a full image-shaped map.

    Args:
        weights: NMF basis weights matrix W of shape (n_selected_pixels, n_components).
        pixel_mask: Boolean mask used to select pixels from the original image.
        image_shape: Original sample image shape, e.g. sample[feature_list[0]].shape.

    Returns:
        A list of component maps, each with the original image shape.
        Pixels that were excluded by the mask remain NaN.
    """
    component_maps = []

    for component_idx in range(weights.shape[1]):
        component_map = np.full(image_shape, np.nan)
        # weights[:, component_idx] has shape (n_selected_pixels,)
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
    """Run the full NMF analysis workflow for a single sample.

    The workflow includes data selection, scaling, NMF factorization, and
    re-mapping component weights back to spatial maps.

    Args:
        sample_index: Integer index into the global DATA list.
        feature_list: Ordered collection of feature names for NMF input.
        n_components: Number of NMF components to compute.
        include_cementum: Whether to use cementum pixels in the input.
        random_state: Seed for reproducible NMF initialization.

    Returns:
        A dictionary containing intermediate objects and final results.
    """
    sample = DATA[sample_index]

    # Build the sparse feature matrix and keep the original pixel mask.
    X, pixel_mask = prepare_feature_stack(sample, feature_list, include_cementum)
    # X shape: (n_selected_pixels, n_features)

    # Scale each feature into [0, 1] so all features contribute comparably.
    scaler = MinMaxScaler()
    X_model = scaler.fit_transform(X)
    # X_model shape: (n_selected_pixels, n_features)

    model = NMF(
        n_components=n_components,
        init="nndsvda",
        max_iter=2000,
        random_state=random_state
    )

    # Fit the NMF model and get the low-rank decomposition.
    W = model.fit_transform(X_model)
    # W shape: (n_selected_pixels, n_components)
    H = model.components_
    # H shape: (n_components, n_features)

    # Convert W back into spatial component maps for visualization.
    component_maps = build_component_maps(W, pixel_mask, sample[feature_list[0]].shape)

    # Normalize reconstruction error by the norm of the input data.
    relative_error = model.reconstruction_err_ / np.linalg.norm(X_model)

    return {
        "sample_index": sample_index,
        "feature_list": list(feature_list),
        "n_components": n_components,
        "include_cementum": include_cementum,
        "sample": sample,
        "X": X,
        "X_model": X_model,
        "W": W,
        "H": H,
        "pixel_mask": pixel_mask,
        "component_maps": component_maps,
        "reconstruction_error": model.reconstruction_err_,
        "relative_reconstruction_error": relative_error,
        "n_iter": model.n_iter_,
    }


def print_nmf_summary(results):
    """Print a readable summary of NMF model parameters and component loadings.

    Args:
        results: Dictionary produced by run_nmf_flow(...).
    """
    print("NMF setup")
    print(f"sample_index      : {results['sample_index']}")
    print(f"feature_list      : {results['feature_list']}")
    print(f"n_components      : {results['n_components']}")
    print(f"include_cementum  : {results['include_cementum']}")
    print(f"reconstruction_err: {results['reconstruction_error']:.6f}")
    print(f"relative_error    : {results['relative_reconstruction_error']:.2%}")
    print(f"iterations        : {results['n_iter']}")

    print("\nComponent loadings")
    for component_idx, component_values in enumerate(results["H"]):
        print(f"\nComponent {component_idx}")
        for feature_name, value in zip(results["feature_list"], component_values):
            print(f"  {feature_name:<24} {value:.3f}")


def plot_component_maps(results):
    """Display the reconstructed NMF component maps with the dentin boundary overlay.

    Args:
        results: Dictionary produced by run_nmf_flow(...).

    Behavior:
        Creates a grid of subplots with one image per NMF component.
        Overlays the dentin mask contour in cyan to show anatomical context.
    """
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

    # Turn off any unused subplot axes if the grid is larger than the number of components.
    for idx in range(n_components, len(axes)):
        axes[idx].axis("off")

    fig.suptitle("Spatial distribution of NMF components", fontsize=16)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Example usage when running nmfFlow.py directly.
    results = run_nmf_flow(
        sample_index=16,
        feature_list=["Sr_K", "Zn_K", "a_Å", "c_Å", "Ca_K", "scale"],
        n_components=3,
        include_cementum=False,
    )
    print_nmf_summary(results)
    plot_component_maps(results)

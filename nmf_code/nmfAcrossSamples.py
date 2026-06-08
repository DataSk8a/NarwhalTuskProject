import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import non_negative_factorization

from nmf_code.nmfFlow import DATA, build_component_maps, prepare_feature_stack, run_nmf_flow, print_nmf_summary


def apply_components_to_sample(nmf_results, sample_index):
    """Calculate spatial weights for fixed H components on another sample."""
    sample = DATA[sample_index]
    feature_list = nmf_results["feature_list"]

    X, pixel_mask = prepare_feature_stack(
        sample,
        feature_list,
        nmf_results["include_cementum"],
    )

    # Use the scaling learned during the original single-sample NMF.
    X_scaled = nmf_results["scaler"].transform(X)
    X_scaled = np.clip(X_scaled, 0, None)

    # H is fixed. Only W, the spatial component weights, is calculated.
    W, fixed_H, n_iter = non_negative_factorization(
        X_scaled,
        H=nmf_results["H"],
        n_components=nmf_results["n_components"],
        init="custom",
        update_H=False,
        max_iter=2000,
        random_state=0,
    )

    reconstruction = W @ fixed_H
    relative_error = np.linalg.norm(X_scaled - reconstruction) / np.linalg.norm(
        X_scaled
    )

    return {
        "sample_index": sample_index,
        "W": W,
        "H": fixed_H,
        "component_maps": build_component_maps(
            W, pixel_mask, sample[feature_list[0]].shape
        ),
        "relative_reconstruction_error": relative_error,
        "n_iter": n_iter,
    }


def apply_components_to_all_samples(nmf_results):
    """Apply one sample's fixed NMF components to every other sample."""
    reference_index = nmf_results["sample_index"]
    return {
        sample_index: apply_components_to_sample(nmf_results, sample_index)
        for sample_index in DATA
    }


def plot_components_on_all_samples(sample_results, cmap="inferno", percentile_trim = 2):
    """Plot each fixed component's spatial weights on all projected samples."""
    if not sample_results:
        raise ValueError("No sample results were provided.")

    sample_indices = list(sample_results)
    n_components = len(sample_results[sample_indices[0]]["component_maps"])
    cols = min(4, len(sample_indices))
    rows = int(np.ceil(len(sample_indices) / cols))

    for component_index in range(n_components):
        # Pool all values for this component across every sample, then trim outliers
        all_values = np.concatenate([
            sample_results[s]["component_maps"][component_index].ravel()
            for s in sample_indices
        ])
        vmin = np.nanpercentile(all_values, percentile_trim)
        vmax = np.nanpercentile(all_values, 100 - percentile_trim)
        print(f"Component {component_index}: min={all_values.min():.4f}, max={all_values.max():.4f}, "
              f"vmin={vmin:.4f}, vmax={vmax:.4f}")
        fig, axes = plt.subplots(
            rows,
            cols,
            figsize=(4 * cols, 4 * rows),
            squeeze=False,
        )
        axes = axes.ravel()

        for axis, sample_index in zip(axes, sample_indices):
            component_map = sample_results[sample_index]["component_maps"][
                component_index
            ]
            image = axis.imshow(component_map, cmap=cmap, vmin = vmin, vmax = vmax)
            axis.set_title(f"Sample {sample_index}")
            axis.axis("off")
            fig.colorbar(image, ax=axis, fraction=0.046)

        for axis in axes[len(sample_indices) :]:
            axis.axis("off")

        fig.suptitle(f"Fixed component {component_index} on all other samples")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # This is the only NMF fit. Its H components remain fixed afterward.
    original_nmf = run_nmf_flow(
        sample_index=16,
        feature_list=["Sr_K", "Zn_K", "a_Å", "c_Å", "Ca_K", "scale"],
        n_components=3,
        include_cementum=False,
    )

    print_nmf_summary(original_nmf)
    other_samples = apply_components_to_all_samples(original_nmf)

    for sample_index, result in other_samples.items():
        print(
            f"Sample {sample_index:<2}: "
            f"relative error {result['relative_reconstruction_error']:.2%}"
        )

    plot_components_on_all_samples(other_samples)

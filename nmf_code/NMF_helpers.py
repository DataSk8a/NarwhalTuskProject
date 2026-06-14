import numpy as np
from sklearn.decomposition import NMF
import matplotlib.pyplot as plt

def concatenate_matrices(X):
    """
    Flatten and stack any number of equally sized feature matrices.
    Ends up returning (pixels x features) size matrix
    """
    if not X:
        raise ValueError("At least one feature matrix is required.")
    return np.column_stack([np.asarray(feature).ravel() for feature in X])

def NMF_new(optimal_rank, df):
    model = NMF(n_components=optimal_rank, init="nndsvda")
    model.fit(df)

    # df shape: (n_samples, n_features)
    W = model.fit_transform(df)  # Feature matrix
    # W shape: (n_samples, optimal_rank)

    for component in model.components_:
        print(component)
        # model.components_ shape: (optimal_rank, n_features)


def explain_h_components(H, feature_names, title="NMF H Interpretation"):
    """
    Print and plot how each feature contributes to each NMF component.
    H shape: (n_components, n_features)
    """
    H = np.asarray(H, dtype=float)

    # H is expected to have shape (n_components, n_features).
    if H.ndim != 2:
        raise ValueError("H must be a 2D array with shape (n_components, n_features).")
    if len(feature_names) != H.shape[1]:
        raise ValueError("feature_names length must match number of H columns.")

    # Normalize each component to percentage contributions for readability.
    row_sums = H.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    H_pct = 100.0 * H / row_sums

    print(f"\n{title}")
    for c in range(H.shape[0]):
        print(f"\nComponent {c} (% contribution):")
        order = np.argsort(H_pct[c])[::-1]
        for idx in order:
            print(f"  {feature_names[idx]}: {H_pct[c, idx]:.1f}%")

    n_components = H.shape[0]
    fig, axes = plt.subplots(1, n_components, figsize=(4 * n_components, 4))
    if n_components == 1:
        axes = [axes]

    for c in range(n_components):
        order = np.argsort(H_pct[c])[::-1]
        labels = [feature_names[i] for i in order]
        values = H_pct[c, order]

        axes[c].bar(range(len(values)), values)
        axes[c].set_xticks(range(len(values)))
        axes[c].set_xticklabels(labels, rotation=45, ha="right")
        axes[c].set_ylabel("Contribution (%)")
        axes[c].set_title(f"Component {c}")

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()

    return H_pct

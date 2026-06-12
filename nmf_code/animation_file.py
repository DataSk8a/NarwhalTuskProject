import matplotlib.animation as animation
from helper_functions import *
from nmf_code.NMF_helpers import concatenate_matrices
from sklearn.decomposition import NMF
from sklearn.preprocessing import MinMaxScaler
data = load_data()

feature_names = ["a_Å", "c_Å", "ACS_parallel_c_nm", "ACS_perpendicular_c_nm", "texture"] # edit this
# feature_names = ["Sr_K", "Zn_K", "a_Å"]
# feature_names = ["a_Å", "ACS_parallel_c_nm", "ACS_perpendicular_c_nm", "Ca_K", "c_Å", "scale", "Sr_K", "texture",
                # "volume_Å^3", "Zn_K"]

def NMF_df(df):
    model = NMF(n_components=3, init="nndsvd") #Nonnegative Double Singular Value Decomposition initialization
    model.fit(df)
    W = model.fit_transform(df)
    H = model.components_
    V = np.dot(W, H)
    return V, W, H

n_components = 3
fig, axes = plt.subplots(1, n_components, figsize=(4 * n_components, 4))


def animate(frame):
    for ax in axes:
        ax.clear()
    scaler = MinMaxScaler()
    GROUP = concatenate_matrices([treat_nans(data[frame][name]) for name in feature_names])
    GROUP_scaled = scaler.fit_transform(GROUP)
    V, W, H = NMF_df(GROUP_scaled)

    H = np.asarray(H, dtype=float)
    row_sums = H.sum(axis=1, keepdims=True) # sums each row corresponding to a component
    row_sums[row_sums == 0] = 1.0           # avoid dividing by zero, removes load
    H_pct = 100.0 * H / row_sums            # creates percentage loadings of features in components to sort by later
    color_palette = ["#3BCEFF", "#5E72FF", "#0EE322", "#81FF42", "#E30ED4"] # unique colors for features
    label_color_map = {name: color_palette[i % len(color_palette)]          # mapped to the names before rearranging
                       for i, name in enumerate(feature_names)}

    for c in range(n_components):
        order = np.argsort(H_pct[c])[::-1] # sorts the components, attempting to solve identifiability
        labels = [feature_names[i] for i in order]
        values = H_pct[c, order]
        bar_colors = [label_color_map[label] for label in labels]
        axes[c].bar(range(len(values)), values, color = bar_colors)
        axes[c].set_xticks(range(len(values)))
        axes[c].set_xticklabels(labels, rotation=45, ha="right")
        axes[c].set_ylabel("Contribution (%)")
        axes[c].set_title(f"Component {c}")
    fig.suptitle(f"Sample {frame}")


anim = animation.FuncAnimation(fig, animate, frames = sample_numbers, interval = 1000)
plt.show()

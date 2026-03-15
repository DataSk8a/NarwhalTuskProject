### save the following: a_Å, ACS_parallel_c_nm, ACS_perpendicular_c_nm, c_Å, Ca_K, scale, Sr_K, texture,
# (volume_Å^3), Zn_K, dentin_mask, cementum_mask

import matplotlib.pyplot as plt

from starter_tusk import load_data
def plot_snippet(data, cmap = "inferno", mask = None):
    ## plot snippet with inferno, use "bone" for black/white
    fig, ax = plt.subplots()

    im = ax.matshow(data, cmap=cmap)
    ax.contour(mask, levels=[0.5], colors='lime', linewidths=1)
    fig.colorbar(im)
    plt.show()
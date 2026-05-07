import numpy as np
import matplotlib.pyplot as plt
import h5py
from os import environ
from collections import defaultdict

#### Helpers to import data

sample_names = ["a_Å", "ACS_parallel_c_nm", "ACS_perpendicular_c_nm", "c_Å", "Ca_K", "scale", "Sr_K", "texture",
                "volume_Å^3", "Zn_K", "dentin_mask", "cementum_mask"]
sample_numbers = [1, 2, 4, 5, 7, 9, 11, 13, 14, 15, 16, 18]
sample_crops = {
    1:  (1,  80),
    2:  (1, 190),
    4:  (3, 211),
    5:  (2, 204),
    7:  (2, 204),
    9:  (3, 263),
    11: (2, 255),
    13: (2, 299),
    14: (0, 266),
    15: (0, 317),
    16: (1, 199),
    18: (3, 300)
}

### (Please note sample 18 in the code is the same as sample 17 of the tusk pieces. It was wrongly labeled when measured)
def load_data():
    dataPath = environ["DataPath"]
    dataset_dict = {}
    for sample_number in sample_numbers:
            # Load data
            dataset_dict[sample_number] = {}
            data_file = rf'{dataPath}\Nar%d_cut2_ROI.h5' % sample_number
            with h5py.File(data_file, 'r') as f:
                for key in f:
                    dataset_dict[sample_number][key] = f[key][()]
    # crop data
    for sample_number in sample_numbers:
        for key in dataset_dict[sample_number]:
            if key != "cementum_mask" and key != "dentin_mask":
                dataset_dict[sample_number][key] = np.array(dataset_dict[sample_number][key])[:,sample_crops[sample_number][0]:sample_crops[sample_number][1]]

    # print("Data loaded successfully")
    return dataset_dict


def load_data_as_one():
    data = load_data()
    by_key = defaultdict(list)

    for sample in data:
        for key, vals in data[sample].items():
            by_key[key].append(vals)
    print("Data concatenated successfully")
    return by_key



#### helpers to treat NaN's
def transform_nans(data):
    '''
    :param data: a chunk as such: data[index][parameter]
    :return: the snippet where bordering nans are zero, and nans within the sample are interpolated from row means
    '''
    result = data.copy()
    for row in range(len(data)):
        if not np.isnan(data[row][0]) and not np.isnan(data[row][-1]):
            x = np.arange(len(data[row]))
            mask = ~np.isnan(data[row])
            result[row] = np.interp(x, x[mask], data[row][mask])
        else:
            result[row] = np.nan_to_num(data[row], nan=0)
    return result


def interpolate(row):
    n = len(np.nan_to_num(row, nan = 1))
    x = np.arange(n)
    mask = ~np.isnan(row)
    interp_vals = np.interp(x, x[mask], row[mask])
    return interp_vals

def treat_nans(data):
    data = np.array(data, dtype=float)
    result = data.copy()

    for row in range(len(data)):
        if not np.isnan(data[row][0]) and not np.isnan(data[row][-1]):
            ### check if the edges are nans, then we assume they are the scan edges.
            result[row] = interpolate(data[row])
        else:
            result[row] = np.nan_to_num(data[row], nan=0)

    assert np.isnan(result).sum() == 0
    return result


#### helper to plot snippets

def plot_snippet(data, cmap = "inferno", mask = None):
    ## plot snippet with inferno, use "bone" for black/white
    fig, ax = plt.subplots()
    im = ax.matshow(data, cmap=cmap)
    ax.grid(False)
    # ax.contour(mask, levels=[0.5], colors='lime', linewidths=1)
    fig.colorbar(im)
    plt.show()
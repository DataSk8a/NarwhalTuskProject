'''
This file contains the basic functions needed for this project to run. Import functions, treating the
NaN values, as well as simple plotting functions. Importing * from this file also imports packages np and plt.
'''

import numpy as np
import matplotlib.pyplot as plt
import h5py
from os import environ
from collections import defaultdict


# names of the sample features used in this project:
sample_names = ["a_Å", "ACS_parallel_c_nm", "ACS_perpendicular_c_nm", "c_Å", "Ca_K", "scale", "Sr_K", "texture",
                "volume_Å^3", "Zn_K", "dentin_mask", "cementum_mask"]
# the sample indexes in the data dictionary:
sample_numbers = [1, 2, 4, 5, 7, 9, 11, 13, 14, 15, 16, 18]
# We crop the samples according to the below indexes;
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

### (Please note sample 18 in the code is the same as sample 17 of the tusk pieces;
### it was wrongly labeled when measured)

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
    '''
    loads the data as usual and flips the keys in the dictionary.
    :return: dictionary indexed as data["feature"][sample_idx]
    '''
    data = load_data()
    by_key = defaultdict(list)

    for sample in data:
        for key, vals in data[sample].items():
            by_key[key].append(vals)
    # print("Data concatenated successfully")
    return by_key



#### Helpers to treat NaN's

def interpolate(row):
    '''
    At each point, linearly interpolates between the nearest
    known non-NaN neighbours.
    :param row: array-like 1D list of values
    :return:
    '''
    n = len(row)
    x = np.arange(n)        # [0, 1, ..., n-1]
    mask = ~np.isnan(row)   # True if data is not NaN
    interp_vals = np.interp(x, x[mask], row[mask])
    return interp_vals

def treat_nans(data):
    '''
    sets edge cases NaNs to zero, and interpolates NaNs within the sample
    :param data: a 2D array of data
    :return: the treated array, a mask which is true if a row is an edge row
    '''
    data = np.array(data, dtype=float)
    result = data.copy()

    for row in range(len(data)):
        if not np.isnan(data[row][0]) and not np.isnan(data[row][-1]):
            # If the sample edges are not NaN's, we interpolate to fill in the "holes".
            result[row] = interpolate(data[row])
        else:
            # if the sample edges are NaN's, we just set the NaN values to zero as this
            # indicates the row is the edge of the sample.
            result[row] = np.nan_to_num(data[row], nan=0)
    assert np.isnan(result).sum() == 0
    return result


#### helper to plot snippets

def plot_snippet(data, cmap = "inferno", mask = None):
    '''
    :param data: 2D array-like; a sample feature
    :param cmap: String with a valid colormap
    :param mask: dentin_mask or cementum_mask, default None
    :return: None, plots a snippet of the data
    '''
    ## plot snippet with inferno, use "bone" for black/white
    fig, ax = plt.subplots()
    im = ax.matshow(data, cmap=cmap)
    ax.grid(False)
    # ax.contour(mask, levels=[0.5], colors='lime', linewidths=1)
    fig.colorbar(im)
    plt.show()
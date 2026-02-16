import numpy as np
import h5py
from os import environ

sample_numbers = [1, 2, 4, 5, 7, 9, 11, 13, 14, 15, 16, 18]

### (Please note sample 18 in the code is the same as sample 17 of the tusk pieces. It was wrongly labeled when measured)
def load_data():
    dataPath = environ["DataPath"]
    dataset_dict = {}
    for sample_number in sample_numbers:
            # Load data
            print(sample_number)
            dataset_dict[sample_number] = {}
            data_file = rf'{dataPath}\Nar%d_cut2_ROI.h5' % sample_number
            with h5py.File(data_file, 'r') as f:
                for key in f:
                    dataset_dict[sample_number][key] = f[key][()]
    return dataset_dict

load_data()
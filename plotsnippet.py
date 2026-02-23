### save the following: a_Å, ACS_parallel_c_nm, ACS_perpendicular_c_nm, c_Å, Ca_K, scale, Sr_K, texture,
# (volume_Å^3), Zn_K, dentin_mask, cementum_mask

from starter_tusk import load_data
import matplotlib.pyplot as plt

dataset_dict = load_data()

### idx selects sample number
sample_numbers = [1, 2, 4, 5, 7, 9, 11, 13, 14, 15, 16, 18]
idx = 16
var = 'Sr_K'

## plot snippet with inferno, use "bone" for black/white
fig, ax = plt.subplots()
data = dataset_dict[idx][var]

im = ax.matshow(data, cmap = "bone")
fig.colorbar(im)
plt.show()
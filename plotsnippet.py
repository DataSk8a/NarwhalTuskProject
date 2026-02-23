### save the following: a_Å, ACS_parallel_c_nm, ACS_perpendicular_c_nm, c_Å, Ca_K, scale, Sr_K, texture,
# (volume_Å^3), Zn_K, dentin_mask, cementum_mask

from starter_tusk import load_data
import matplotlib.pyplot as plt

dataset_dict = load_data()

### idx selects sample number
sample_numbers = [1, 2, 4, 5, 7, 9, 11, 13, 14, 15, 16, 18]
sliced_data = [[1, ],[4, 124, 1185]]
idx = 4

if idx == 4:
    h = 1185
    l = 124
elif idx == 2:
    pass

a_Å = dataset_dict[idx]['a_Å']
srk = dataset_dict[idx]['Sr_K']
ACS_parallel_c_nm = dataset_dict[idx]['ACS_parallel_c_nm']
ACS_perpendicular_c_nm = dataset_dict[idx]['ACS_perpendicular_c_nm']
c_Å = dataset_dict[idx]['c_Å']
Ca_K =dataset_dict[idx]['Ca_K']
scale = dataset_dict[idx]['scale']
Sr_K = dataset_dict[idx]['Sr_K']
texture = dataset_dict[idx]['texture']
# volume_Å_3 = dataset_dict[idx]['volume_Å_3'] # this one is to be ignored for now
Zn_K = dataset_dict[idx]['Zn_K']

## plot snippet with inferno, use "bone" for black/white
fig, ax = plt.subplots()
data = dataset_dict[idx]['Zn_K']

im = ax.matshow(Zn_K, cmap = "nipy_spectral")
fig.colorbar(im)
plt.show()
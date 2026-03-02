### save the following: a_Å, ACS_parallel_c_nm, ACS_perpendicular_c_nm, c_Å, Ca_K, scale, Sr_K, texture, (volume_Å^3), Zn_K

from starter_tusk import load_data
import matplotlib.pyplot as plt

dataset_dict = load_data()

### idx selects sample number
idx = 15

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
dentin = dataset_dict[idx]['dentin_mask']
cementum = dataset_dict[idx]['cementum_mask']

## plot snippet with inferno, use "bone" for black/white
fig, ax = plt.subplots()
im = ax.matshow(texture, cmap = "Greys")
fig.colorbar(im)
plt.show()

#fig, axes = plt.subplots(1, 2)
#axes[0].matshow(Sr_K, cmap = "inferno")
#axes[1].matshow(dentin, cmap = "inferno")
#plt.tight_layout()
#plt.show()
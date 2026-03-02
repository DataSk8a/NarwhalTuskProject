### save the following: a_Å, ACS_parallel_c_nm, ACS_perpendicular_c_nm, c_Å, Ca_K, scale, Sr_K, texture, (volume_Å^3), Zn_K

from starter_tusk import load_data
import matplotlib.pyplot as plt

dataset_dict = load_data()

### idx selects sample number
idx = 15

a_Å = dataset_dict[idx]['a_Å'] # width of unit cell (size of the repeating unit building up the crystals), units 0.1 nm = 1 Å
c_Å = dataset_dict[idx]['c_Å'] # length of unit cell (size of the repeating unit building up the crystals), units 0.1 nm = 1 Å

ACS_parallel_c_nm = dataset_dict[idx]['ACS_parallel_c_nm'] #average size of crystals parallel to the c-axis in nm
ACS_perpendicular_c_nm = dataset_dict[idx]['ACS_perpendicular_c_nm'] #average size of crystals perpendicular to the c-axis (and thus in the plane containing the a-axis) in nm

scale = dataset_dict[idx]['scale'] # amount of crystal unit cells in a given pixel determined from the diffraction data
texture = dataset_dict[idx]['texture'] #measure of how far crystals are from being randomly oriented. For random orientation texture is 1 and for perfect alignment on one direction it is infinite

Ca_K =dataset_dict[idx]['Ca_K'] #quantification of Ca content
Sr_K = dataset_dict[idx]['Sr_K'] #quantification of Sr content
Zn_K = dataset_dict[idx]['Zn_K'] #quantification of Zn content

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
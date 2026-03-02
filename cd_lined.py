from starter_tusk import load_data
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
 
dataset_dict = load_data()

### idx selects sample number
#sample_numbers = [1, 2, 4, 5, 7, 9, 11, 13, 14, 15, 16, 18]
idx = 4

a_Å = dataset_dict[idx]['a_Å'] # width of unit cell (size of the repeating unit building up the crystals), units 0.1 nm = 1 Å
c_Å = dataset_dict[idx]['c_Å'] # length of unit cell (size of the repeating unit building up the crystals), units 0.1 nm = 1 Å

ACS_parallel_c_nm = dataset_dict[idx]['ACS_parallel_c_nm'] # average size of crystals parallel to the c-axis in nm
ACS_perpendicular_c_nm = dataset_dict[idx]['ACS_perpendicular_c_nm'] # average size of crystals perpendicular to the c-axis (and thus in the plane containing the a-axis) in nm

scale = dataset_dict[idx]['scale'] # amount of crystal unit cells in a given pixel determined from the diffraction data
texture = dataset_dict[idx]['texture'] # measure of how far crystals are from being randomly oriented. For random orientation texture is 1 and for perfect alignment on one direction it is infinite
# volume_Å_3 = dataset_dict[idx]['volume_Å_3'] # volume of unit cell, derived from a_Å and c_Å and not independent information # this one is to be ignored for now

Sr_K = dataset_dict[idx]['Sr_K'] # quantification of Sr content
Zn_K = dataset_dict[idx]['Zn_K'] # quantification of Zn content

Ca_K =dataset_dict[idx]['Ca_K'] # quantification of Ca content

dentin = dataset_dict[idx]['dentin_mask']
cementum = dataset_dict[idx]['cementum_mask']

#----------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3)



im1 = axes[0].imshow(Sr_K, cmap="inferno")
axes[0].contour(cementum, levels=[0.5], colors='lime', linewidths=1)
axes[0].set_title("Sr_K")

im2 = axes[1].imshow(scale, cmap="Greys")
axes[1].contour(cementum, levels=[0.5], colors='lime', linewidths=1)
axes[1].set_title("scale")

im3 = axes[2].imshow(Ca_K, cmap="inferno")
axes[2].contour(cementum, levels=[0.5], colors='lime', linewidths=1)
axes[2].set_title("Ca_K")

fig.suptitle(f"Sample Number {idx}", fontsize=16)
plt.tight_layout()
plt.show()

print(np.array(Sr_K))

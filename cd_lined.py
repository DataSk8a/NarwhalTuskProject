from starter_tusk import load_data
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
 
dataset_dict = load_data()

### idx selects sample number
#sample_numbers = [1, 2, 4, 5, 7, 9, 11, 13, 14, 15, 16, 18]
idx = 4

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


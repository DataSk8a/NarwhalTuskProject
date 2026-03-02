from starter_tusk import load_data
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

dataset_dict = load_data()

idx = 18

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

print(dentin.shape)
print(Sr_K[,3:300].shape)
#Sr_K_cropped = np.delete(Sr_K, [0:79], 1)
#print(Sr_K_cropped.shape)


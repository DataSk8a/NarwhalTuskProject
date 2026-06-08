This repository contains all the files from our work this semester.

Explanations of variables we use in this project:

- cementum_mask: 1 is cementum side.
- dentin_mask: 1 is dentin side.
- a_Å: width of unit cell (size of the repeating unit building up the crystals), units 0.1 nm = 1 Å
- ACS_parallel_c_nm: average size of crystals parallel to the c-axis in nm
- ACS_perpendicular_c_nm: average size of crystals perpendicular to the c-axis (and thus in the plane containing the a-axis) in nm
- c_Å: length of unit cell (size of the repeating unit building up the crystals), units 0.1 nm = 1 Å
- Ca_K: quantification of Ca content
- scale: amount of crystal unit cells in a given pixel determined from the diffraction data
- Sr_K: quantification of Sr content
- texture: measure of how far crystals are from being randomly oriented. 
  - for random orientation texture is 1 and for perfect alignment on one direction it is infinite
- Zn_K: quantification of Zn content


PCA First analysis: dentin_mask, cementum_mask, Zn_k, Sr_K
Group zero NMF: a_Å, c_Å, ACS_parallel, ACS_perpendicular, texture
Group one NMF: Sr_K, Zn_K, a_Å

Try to group (group zero)  and compare also with zinc,strontium


Remember GAI declaration!
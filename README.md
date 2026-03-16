Explanations of variables:

cementum_mask: 1 is cementum side, 
dentin_mask: 0 is dentine side.
002_peak_pos: position of a given peak in the diffraction data - IGNORE
310_peak_pos: position of a given peak in the diffraction data - IGNORE
a_Å: width of unit cell (size of the repeating unit building up the crystals), units 0.1 nm = 1 Å - USE
ACS_parallel_c_nm: average size of crystals parallel to the c-axis in nm - USE
ACS_perpendicular_c_nm: average size of crystals perpendicular to the c-axis (and thus in the plane containing the a-axis) in nm - USE
Ar_K: quantification of Ar content - IGNORE
Br_K: quantification of Br content - IGNORE
c_Å: length of unit cell (size of the repeating unit building up the crystals), units 0.1 nm = 1 Å - USE
Ca_K: quantification of Ca content - perhaps use, to be decided
Co_K: quantification of Co content - IGNORE
Cr_K: quantification of Cr content - IGNORE
Cu_K: quantification of Cu content - IGNORE
Fe_K: quantification of Fe content - IGNORE
Hg_L: quantification of Hg content - IGNORE
Mn_K: quantification of Mn content - IGNORE
Ni_K: quantification of Ni content - IGNORE
Pb_L: quantification of Pb content - IGNORE
scale: amount of crystal unit cells in a given pixel determined from the diffraction data - USE
Sr_K: quantification of Sr content - USE
texture: measure of how far crystals are from being randomly oriented. For random orientation texture is 1 and for perfect alignment on one direction it is infinite - USE
volume_Å^3: volume of unit cell, derived from a_Å and c_Å and not independent information - ignore at first
Zn_K: quantification of Zn content - USE


PCA First analysis: dentin_mask, cementum_mask, Zn_k, Sr_K
Group zero NMF: a_Å, c_Å, ACS_parallel, ACS_perpendicular, texture
Group one NMF: Sr_K, Zn_K, a_Å

Try to group (group zero)  and compare also with zinc,strontium

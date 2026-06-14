# Data Project: Heterogeneous Biomineralization of Bone in Narwhal Tusk
This Data Project is a collaboration between the Department of Mathematics and Department of Chemistry of Aarhus University.

Introducing our team : Gaby, Marie, and Tobias BP 

We did the project together with the supervision from Henrik Birkedal and Peter Alling Strange Vibe.

## Contents of this repository
This repository contains all the files from our work this semester in python script and/or in jupyter notebook.

## Explanations of variables used in this project
#### Dentin and Cementum structuring
- **cementum_mask**: 1 is cementum side.
- **dentin_mask**: 1 is dentin side.

#### Crystalline Components
- **a_Å**: width of unit cell (size of the repeating unit building up the crystals), units 0.1 nm = 1 Å
- **c_Å**: length of unit cell (size of the repeating unit building up the crystals), units 0.1 nm = 1 Å
- **ACS_parallel_c_nm**: average size of crystals parallel to the c-axis in nm
- **ACS_perpendicular_c_nm**: average size of crystals perpendicular to the c-axis (and thus in the plane containing the a-axis) in nm
- **scale**: amount of crystal unit cells in a given pixel determined from the diffraction data
- **texture**: measure of how far crystals are from being randomly oriented. For random orientation texture is 1 and for perfect alignment on one direction it is infinite

#### Chemical Components
- **Ca_K**: quantification of Calcium content
- **Sr_K**: quantification of Strontium content
- **Zn_K**: quantification of Zinc content

## Guide for going through the repository
The final report of this project can be seen in the file Main_Report.ipynb

The rest of the repository is supplementary, such as helper functions that supports the construction of the final report.
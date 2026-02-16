from starter_tusk import load_data
import numpy as np
import matplotlib.pyplot as plt

data_dict = load_data()

print(data_dict[1]['Zn_K'])

plt.plot(data_dict[1]['Zn_K'])
plt.show()
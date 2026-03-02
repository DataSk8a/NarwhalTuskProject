import pandas as pd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.cluster import KMeans

url = "https://raw.githubusercontent.com/j4-metrics/data_science_projects/main/cc_general.csv"
df = pd.read_csv(url)
print(df)

df.drop(columns = ['CUST_ID', 'TENURE'], inplace = True)

missing = df.isna().sum()
print(missing)

df.fillna(df.median(), inplace = True)
missing = df.isna().sum()

from sklearn.preprocessing import Normalizer
normal_values = Normalizer().fit_transform(df.values)
print(normal_values)

pca = PCA()
pca.fit(normal_values)
per_var = np.round(pca.explained_variance_ratio_*100, decimals = 1)

plt.figure(figsize = (10,6))
plt.plot(range(1, len(per_var)+1), per_var.cumsum(), marker = "o", linestyle = "--")
plt.grid()
plt.ylabel("Percentage Cumulative of Explained Variance")
plt.xlabel("Number of Components")
plt.title("Explained Variance by Component")
plt.show()

pca = PCA(n_components = 5)
pca.fit(normal_values)

scores_pca = pca.transform(normal_values)

WCSS = []

for i in range(1,30):
  kmeans_pca = KMeans(n_clusters = i, init = "k-means++", random_state = 42)
  kmeans_pca.fit(scores_pca)
  WCSS.append(kmeans_pca.inertia_)

plt.figure(figsize = (10,6))
plt.plot(range(1,30), WCSS, marker = "o", linestyle = "--")
plt.grid()
plt.title("Cluster using PCA Scores")
plt.ylabel("WCSS")
plt.xlabel("N Clusters")
plt.show()

kmeans_pca = KMeans(n_clusters = 5, init = "k-means++", random_state = 42)
kmeans_pca.fit(scores_pca)
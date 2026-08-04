from sklearn.datasets import fetch_openml
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, confusion_matrix
from sklearn.neighbors import NearestNeighbors
import pickle

mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
mnist.target = mnist.target.astype(np.uint8)
X = mnist["data"]
y = mnist["target"]

silhouette_scores = []
for i in range(6, 13):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X)
    score = silhouette_score(X, kmeans.labels_)
    silhouette_scores.append(score)

with open("kmeans_sil.pkl", "wb") as f:
    pickle.dump(silhouette_scores, f)

kmeans10 = KMeans(n_clusters=10, random_state=42, n_init=10)
kmeans10.fit(X)

conf_matrix = confusion_matrix(y, kmeans10.labels_)
max_indices = np.argmax(conf_matrix, axis=1)
kmeans_argmax = sorted(list(set(max_indices)))

with open("kmeans_argmax.pkl", "wb") as f:
    pickle.dump(kmeans_argmax, f)

nn = NearestNeighbors(n_neighbors=2)
nn.fit(X)
distances, _ = nn.kneighbors(X[:300])

dist_values = distances[:, 1]
dist_values = dist_values[dist_values > 0]
dist_sorted = np.sort(dist_values)[:10]

with open("dist.pkl", "wb") as f:
    pickle.dump(list(dist_sorted), f)

s = np.mean(dist_values)
eps_values = [s, s + 0.25 * s, s + 0.50 * s, s + 0.75 * s]
dbscan_len = []

for eps in eps_values:
    dbscan = DBSCAN(eps=eps)
    dbscan.fit(X)
    n_clusters = len(set(dbscan.labels_))
    dbscan_len.append(n_clusters)

with open("dbscan_len.pkl", "wb") as f:
    pickle.dump(dbscan_len, f)

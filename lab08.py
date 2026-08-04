from copyreg import pickle

from sklearn import datasets
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA, IncrementalPCA
import pickle
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
import numpy as np
from sklearn.datasets import fetch_openml

data_breast_cancer = datasets.load_breast_cancer()

data_iris = datasets.load_iris()

scale_cancer = StandardScaler()


X_cancer_scaled = scale_cancer.fit_transform(data_breast_cancer.data)

pca_cancer_unscaled = PCA(n_components=0.9)

pca_cancer_scaled = PCA(n_components=0.9)

X_cancer_pca_scaled = pca_cancer_scaled.fit_transform(X_cancer_scaled)

X_cancer_pca = pca_cancer_unscaled.fit_transform(data_breast_cancer.data)

print(
    "scaled shape:",
    X_cancer_pca_scaled.shape,
    "not scaled:",
    data_breast_cancer.data.shape,
)

scale_iris = StandardScaler().fit_transform(data_iris.data)

pca_iris_unscaled = PCA(n_components=0.9)

pca_iris_scaled = PCA(n_components=0.9)

X_iris_pca_scaled = pca_iris_scaled.fit_transform(scale_iris)

X_iris_pca = pca_iris_unscaled.fit_transform(data_iris.data)

print("scaled shape:", X_iris_pca_scaled.shape, "not scaled:", data_iris.data.shape)

with open("pca_bc", "wb") as f:
    pickle.dump(pca_cancer_scaled.explained_variance_ratio_, f)

with open("pca_ir", "wb") as f:
    pickle.dump(pca_iris_scaled.explained_variance_ratio_, f)

importance = sum(
    np.abs(przepis * waga)
    for waga, przepis in zip(
        pca_cancer_scaled.explained_variance_ratio_, pca_cancer_scaled.components_
    )
)

idx_bc = np.argsort(importance)[::-1].tolist()

with open("idx_bc", "wb") as f:
    pickle.dump(idx_bc, f)

importance = sum(
    np.abs(przepis * waga)
    for waga, przepis in zip(
        pca_iris_scaled.explained_variance_ratio_, pca_iris_scaled.components_
    )
)

idx_ir = np.argsort(importance)[::-1].tolist()

with open("idx_ir", "wb") as f:
    pickle.dump(idx_ir, f)

mnist = fetch_openml("mnist_784", version=1, as_frame=False)
X = mnist["data"]

batches = np.array_split(X, 100)

inc_pca = IncrementalPCA(n_components=100)
mse_records = []

for X_batch in batches:
    inc_pca.partial_fit(X_batch)

    X_batch_reduced = inc_pca.transform(X_batch)

    X_batch_recovered = inc_pca.inverse_transform(X_batch_reduced)

    mse = mean_squared_error(X_batch, X_batch_recovered)
    mse_records.append(mse)

inc_pca_mse = [mse_records[0], mse_records[-1]]
with open("inc_pca_mse.pkl", "wb") as f:
    pickle.dump(inc_pca_mse, f)

pca = PCA(n_components=100)
X_reduced = pca.fit_transform(X)
X_recovered = pca.inverse_transform(X_reduced)

pca_mse_value = mean_squared_error(X, X_recovered)

pca_mse = [pca_mse_value]
with open("pca_mse.pkl", "wb") as f:
    pickle.dump(pca_mse, f)

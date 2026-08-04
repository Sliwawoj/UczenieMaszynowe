from sklearn import datasets
from sklearn.svm import LinearSVC, LinearSVR, SVR
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import mean_squared_error
import numpy as np
import pandas as pd
import pickle
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

data_breast_cancer = datasets.load_breast_cancer(as_frame=True)
data_iris = datasets.load_iris(as_frame=True)

X_cancer = data_breast_cancer.data[["mean area", "mean smoothness"]]
y_cancer = data_breast_cancer.target

X_iris = data_iris.data[["petal length (cm)", "petal width (cm)"]]
y_iris = (data_iris.target == 2).astype(int)

X_train_cancer, X_test_cancer, y_train_cancer, y_test_cancer = train_test_split(
    X_cancer, y_cancer, test_size=0.2, random_state=42
)

cancer_svc = LinearSVC(loss="hinge", random_state=42)
cancer_svc.fit(X_train_cancer, y_train_cancer)

cancer_scaled_svc = Pipeline(
    [("scaler", StandardScaler()), ("svc", LinearSVC(loss="hinge", random_state=42))]
)
cancer_scaled_svc.fit(X_train_cancer, y_train_cancer)

bc_acc = [
    cancer_svc.score(X_train_cancer, y_train_cancer),
    cancer_svc.score(X_test_cancer, y_test_cancer),
    cancer_scaled_svc.score(X_train_cancer, y_train_cancer),
    cancer_scaled_svc.score(X_test_cancer, y_test_cancer),
]

with open(BASE_DIR / "bc_acc.pkl", "wb") as f:
    pickle.dump(bc_acc, f)

X_train_iris, X_test_iris, y_train_iris, y_test_iris = train_test_split(
    X_iris, y_iris, test_size=0.2, random_state=42
)

iris_svc = LinearSVC(loss="hinge", random_state=42)
iris_svc.fit(X_train_iris, y_train_iris)

iris_scaled_svc = Pipeline(
    [("scaler", StandardScaler()), ("svc", LinearSVC(loss="hinge", random_state=42))]
)
iris_scaled_svc.fit(X_train_iris, y_train_iris)

iris_acc = [
    iris_svc.score(X_train_iris, y_train_iris),
    iris_svc.score(X_test_iris, y_test_iris),
    iris_scaled_svc.score(X_train_iris, y_train_iris),
    iris_scaled_svc.score(X_test_iris, y_test_iris),
]

with open(BASE_DIR / "iris_acc.pkl", "wb") as f:
    pickle.dump(iris_acc, f)

np.random.seed(42)
size = 900
X = np.random.rand(size) * 5 - 2.5
w4, w3, w2, w1, w0 = 1, 2, 1, -4, 2
y = (
    w4 * (X**4)
    + w3 * (X**3)
    + w2 * (X**2)
    + w1 * X
    + w0
    + np.random.randn(size) * 8
    - 4
)
df = pd.DataFrame({"x": X, "y": y})

X = df[["x"]]
y = df["y"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

linear_svr = Pipeline(
    [("poly", PolynomialFeatures(degree=4, include_bias=False)), ("svr", LinearSVR())]
)
linear_svr.fit(X_train, y_train)

linear_train_mse = mean_squared_error(y_train, linear_svr.predict(X_train))
linear_test_mse = mean_squared_error(y_test, linear_svr.predict(X_test))

svr_poly = SVR(kernel="poly", degree=4)
svr_poly.fit(X_train, y_train)

svr_poly_train_mse = mean_squared_error(y_train, svr_poly.predict(X_train))
svr_poly_test_mse = mean_squared_error(y_test, svr_poly.predict(X_test))

grid_search = GridSearchCV(
    SVR(kernel="poly", degree=4),
    {"C": [0.1, 1, 10], "coef0": [0.1, 1, 10]},
    scoring="neg_mean_squared_error",
)
grid_search.fit(X, y)

best_svr = grid_search.best_estimator_
best_svr.fit(X_train, y_train)

best_train_mse = mean_squared_error(y_train, best_svr.predict(X_train))
best_test_mse = mean_squared_error(y_test, best_svr.predict(X_test))

reg_mse = [linear_train_mse, linear_test_mse, best_train_mse, best_test_mse]

with open(BASE_DIR / "reg_mse.pkl", "wb") as f:
    pickle.dump(reg_mse, f)

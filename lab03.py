import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import pickle
import sys

size = 300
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
df.to_csv("dane_do_regresji.csv", index=None)
df.plot.scatter(x="x", y="y")
# plt.show()

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

lin = LinearRegression()
lin.fit(x_train.reshape(-1, 1), y_train)
y_pred = lin.predict(x_test.reshape(-1, 1))

plt.scatter(x_test, y_test, color="blue", label="Dane testowe")
plt.plot(x_test, y_pred, color="red", label="Predykcje")
plt.legend()
# plt.show()

knn3 = KNeighborsRegressor(n_neighbors=3)
knn3.fit(x_train.reshape(-1, 1), y_train)
y_pred_knn3 = knn3.predict(x_test.reshape(-1, 1))

plt.scatter(x_test, y_test, color="blue", label="Dane testowe")
plt.scatter(x_test, y_pred_knn3, color="green", label="Predykcje KNN")
plt.legend()
# plt.show()

knn5 = KNeighborsRegressor(n_neighbors=5)
knn5.fit(x_train.reshape(-1, 1), y_train)
y_pred_knn5 = knn5.predict(x_test.reshape(-1, 1))

plt.scatter(x_test, y_test, color="blue", label="Dane testowe")
plt.scatter(x_test, y_pred_knn5, color="orange", label="Predykcje KNN5")
plt.legend()
# plt.show()

print(f"Liniowy:  {sys.getsizeof(lin)}")
print(f"KNN3: {sys.getsizeof(knn3)}")
print(f"KNN5: {sys.getsizeof(knn5)}")


poly_features2 = PolynomialFeatures(degree=2, include_bias=False)
X_poly2 = poly_features2.fit_transform(x_train.reshape(-1, 1))
lin_poly2 = LinearRegression()
lin_poly2.fit(X_poly2, y_train)

poly_features3 = PolynomialFeatures(degree=3, include_bias=False)
X_poly3 = poly_features3.fit_transform(x_train.reshape(-1, 1))
lin_poly3 = LinearRegression()
lin_poly3.fit(X_poly3, y_train)

poly_features4 = PolynomialFeatures(degree=4, include_bias=False)
X_poly4 = poly_features4.fit_transform(x_train.reshape(-1, 1))
lin_poly4 = LinearRegression()
lin_poly4.fit(X_poly4, y_train)

poly_features5 = PolynomialFeatures(degree=5, include_bias=False)
X_poly5 = poly_features5.fit_transform(x_train.reshape(-1, 1))
lin_poly5 = LinearRegression()
lin_poly5.fit(X_poly5, y_train)

X_plot = np.linspace(-2.5, 2.5, 100).reshape(-1, 1)

plt.figure(figsize=(10, 6))
plt.scatter(X, y, alpha=0.3, label="Dane")
plt.plot(X_plot, lin.predict(X_plot), label="Liniowa")
plt.plot(X_plot, lin_poly2.predict(poly_features2.transform(X_plot)), label="Poly 2")
plt.plot(X_plot, lin_poly3.predict(poly_features3.transform(X_plot)), label="Poly 3")
plt.plot(X_plot, lin_poly4.predict(poly_features4.transform(X_plot)), label="Poly 4")
plt.plot(X_plot, lin_poly5.predict(poly_features5.transform(X_plot)), label="Poly 5")
plt.legend()
plt.show()

mse_data = {
    "train_mse": [
        mean_squared_error(y_train, lin.predict(x_train.reshape(-1, 1))),
        mean_squared_error(y_train, knn3.predict(x_train.reshape(-1, 1))),
        mean_squared_error(y_train, knn5.predict(x_train.reshape(-1, 1))),
        mean_squared_error(y_train, lin_poly2.predict(X_poly2)),
        mean_squared_error(y_train, lin_poly3.predict(X_poly3)),
        mean_squared_error(y_train, lin_poly4.predict(X_poly4)),
        mean_squared_error(y_train, lin_poly5.predict(X_poly5)),
    ],
    "test_mse": [
        mean_squared_error(y_test, lin.predict(x_test.reshape(-1, 1))),
        mean_squared_error(y_test, knn3.predict(x_test.reshape(-1, 1))),
        mean_squared_error(y_test, knn5.predict(x_test.reshape(-1, 1))),
        mean_squared_error(
            y_test, lin_poly2.predict(poly_features2.transform(x_test.reshape(-1, 1)))
        ),
        mean_squared_error(
            y_test, lin_poly3.predict(poly_features3.transform(x_test.reshape(-1, 1)))
        ),
        mean_squared_error(
            y_test, lin_poly4.predict(poly_features4.transform(x_test.reshape(-1, 1)))
        ),
        mean_squared_error(
            y_test, lin_poly5.predict(poly_features5.transform(x_test.reshape(-1, 1)))
        ),
    ],
}

mse_df = pd.DataFrame(
    mse_data,
    index=[
        "lin_reg",
        "knn_3_reg",
        "knn_5_reg",
        "poly_2_reg",
        "poly_3_reg",
        "poly_4_reg",
        "poly_5_reg",
    ],
)

print(mse_df)
mse_df.to_pickle("mse.pkl")

reg_list = [
    (lin, None),
    (knn3, None),
    (knn5, None),
    (lin_poly2, poly_features2),
    (lin_poly3, poly_features3),
    (lin_poly4, poly_features4),
    (lin_poly5, poly_features5),
]
with open("reg.pkl", "wb") as f:
    pickle.dump(reg_list, f)

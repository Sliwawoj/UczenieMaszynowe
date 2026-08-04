import pickle
from sklearn import datasets
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import mean_squared_error

data_breast_cancer = datasets.load_breast_cancer(as_frame=True)
# print(data_breast_cancer['DESCR'])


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
df.plot.scatter(x="x", y="y")
# plt.show()

X_train, X_test, y_train, y_test = train_test_split(
    df[["x"]], df["y"], test_size=0.2, random_state=42
)

X_cancer = data_breast_cancer.data[["mean texture", "mean symmetry"]]
y_cancer = data_breast_cancer.target

X_train_cancer, X_test_cancer, y_train_cancer, y_test_cancer = train_test_split(
    X_cancer, y_cancer, test_size=0.2, random_state=42
)

clf = DecisionTreeClassifier(random_state=42, max_depth=2)
clf.fit(X_train_cancer, y_train_cancer)

plot_tree(clf)

plt.savefig("bc.png")
plt.clf()
##plt.show()


print("f1 score:", f1_score(y_test_cancer, clf.predict(X_test_cancer)))


for depth in range(1, 11):
    clf = DecisionTreeClassifier(random_state=42, max_depth=depth)
    clf.fit(X_train_cancer, y_train_cancer)
    print(
        f"Depth: {depth}, f1 score test: {f1_score(y_test_cancer, clf.predict(X_test_cancer))}"
    )
    print(
        f"Depth: {depth}, f1 score train: {f1_score(y_train_cancer, clf.predict(X_train_cancer))}"
    )


clf = DecisionTreeClassifier(random_state=42, max_depth=2)
clf.fit(X_train_cancer, y_train_cancer)
score = [
    2,
    f1_score(y_train_cancer, clf.predict(X_train_cancer)),
    f1_score(y_test_cancer, clf.predict(X_test_cancer)),
    accuracy_score(y_train_cancer, clf.predict(X_train_cancer)),
    accuracy_score(y_test_cancer, clf.predict(X_test_cancer)),
]

with open("f1acc_tree.pkl", "wb") as f:
    pickle.dump(score, f)

reg = DecisionTreeRegressor(random_state=42, max_depth=4)
reg.fit(X_train, y_train)

plot_tree(reg)
plt.savefig("reg.png")

plt.clf()


for depth in range(1, 11):
    reg = DecisionTreeRegressor(random_state=42, max_depth=depth)
    reg.fit(X_train, y_train)
    print(
        f"Depth: {depth}, MSE_train: {mean_squared_error(y_train, reg.predict(X_train))}"
    )
    print(
        f"Depth: {depth}, MSE_test: {mean_squared_error(y_test, reg.predict(X_test))}"
    )


reg = DecisionTreeRegressor(random_state=42, max_depth=4)
reg.fit(X_train, y_train)


scores2 = [
    4,
    mean_squared_error(y_train, reg.predict(X_train)),
    mean_squared_error(y_test, reg.predict(X_test)),
]

with open("mse_tree.pkl", "wb") as f:
    pickle.dump(scores2, f)

from sklearn.datasets import fetch_openml
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import train_test_split
import pickle

mnist = fetch_openml("mnist_784", version=1)

# mnist_test = fetch_openml('mnist_784', version=1)

X = mnist.data
y = mnist.target

# y = y.sort_values()
# X = X.reindex(y.index)

# X_train, X_test = X[:56000], X[56000:]
# y_train, y_test = y[:56000], y [56000:]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

y_train_0 = y_train == "0"
y_test_0 = y_test == "0"

sgd_clf = SGDClassifier(random_state=42)
sgd_clf.fit(X_train, y_train_0)

acc_test = sgd_clf.score(X_test, y_test_0)
acc_train = sgd_clf.score(X_train, y_train_0)

# print(acc_test)
# print(acc_train)

with open("sgd_acc.pkl", "wb") as f:
    pickle.dump([acc_train, acc_test], f)

sgd_cva = cross_val_score(sgd_clf, X_train, y_train_0, cv=3, scoring="accuracy")

with open("sgd_cva.pkl", "wb") as f:
    pickle.dump(sgd_cva, f)

sgd_clf_all = SGDClassifier(n_jobs=-1, random_state=42)
sgd_clf_all.fit(X_train, y_train)

y_pred_sgd = sgd_clf_all.predict(X_test)
cnf_matrix_sgd = confusion_matrix(y_test, y_pred_sgd)

# print(cnf_matrix_sgd)

with open("sgd_cmx.pkl", "wb") as f:
    pickle.dump(cnf_matrix_sgd, f)

svc_clf = SVC(random_state=42)
svc_clf.fit(X_train, y_train)
y_pred_svc = svc_clf.predict(X_test)

cnf_matrix_svc = confusion_matrix(y_test, y_pred_svc)
with open("svc_cmx.pkl", "wb") as f:
    pickle.dump(cnf_matrix_svc, f)

# print(X_train.shape, y_train.shape)
# print(X_test.shape, y_test.shape)
# print((np.array(mnist.data.loc[42]).reshape(28, 28) > 0).astype(int))
# pixels = np.array(mnist.data.loc [42]).reshape (28, 28)
# plt.imshow(pixels, cmap='gray')
# plt.show()
# print(type(mnist.data))
# print(type(mnist.target))
# print(mnist.target.head(10))

import pickle
from sklearn import datasets
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier

data_breast_cancer = datasets.load_breast_cancer(as_frame=True)

X_cancer = data_breast_cancer.data[["mean texture", "mean symmetry"]]
y_cancer = data_breast_cancer.target

X_train, X_test, y_train, y_test = train_test_split(
    X_cancer, y_cancer, test_size=0.2, random_state=42
)

clf_voting_hard = VotingClassifier(
    estimators=[
        ("dt", DecisionTreeClassifier()),
        ("lr", LogisticRegression()),
        ("knn", KNeighborsClassifier()),
    ],
    voting="hard",
).fit(X_train, y_train)
print(clf_voting_hard.score(X_test, y_test))

clf_voting_soft = VotingClassifier(
    estimators=[
        ("dt", DecisionTreeClassifier()),
        ("lr", LogisticRegression()),
        ("knn", KNeighborsClassifier()),
    ],
    voting="soft",
).fit(X_train, y_train)
print(clf_voting_soft.score(X_test, y_test))

tree_clf = DecisionTreeClassifier(random_state=42)
log_clf = LogisticRegression(random_state=42)
knn_clf = KNeighborsClassifier()


tree_clf.fit(X_train, y_train)
log_clf.fit(X_train, y_train)
knn_clf.fit(X_train, y_train)
clf_voting_hard.fit(X_train, y_train)
clf_voting_soft.fit(X_train, y_train)


acc_tree = (tree_clf.score(X_train, y_train), tree_clf.score(X_test, y_test))
acc_log = (log_clf.score(X_train, y_train), log_clf.score(X_test, y_test))
acc_knn = (knn_clf.score(X_train, y_train), knn_clf.score(X_test, y_test))
acc_v_hard = (
    clf_voting_hard.score(X_train, y_train),
    clf_voting_hard.score(X_test, y_test),
)
acc_v_soft = (
    clf_voting_soft.score(X_train, y_train),
    clf_voting_soft.score(X_test, y_test),
)

acc_vote_list = [acc_tree, acc_log, acc_knn, acc_v_hard, acc_v_soft]
with open("acc_vote.pkl", "wb") as f:
    pickle.dump(acc_vote_list, f)


vote_objects = [tree_clf, log_clf, knn_clf, clf_voting_hard, clf_voting_soft]
with open("vote.pkl", "wb") as f:
    pickle.dump(vote_objects, f)

clf_bagging = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=30,
    random_state=42,
    max_samples=0.5,
)
clf_bagging.fit(X_train, y_train)
clf_bagging_50 = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    random_state=42,
    n_estimators=30,
    max_samples=0.5,
)
clf_bagging_50.fit(X_train, y_train)
clf_pasting = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    random_state=42,
    n_estimators=30,
    bootstrap=False,
)
clf_pasting.fit(X_train, y_train)
clf_pasting_50 = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    random_state=42,
    n_estimators=30,
    bootstrap=False,
)
clf_pasting_50.fit(X_train, y_train)
clf_random_forest = RandomForestClassifier(random_state=42, n_estimators=30)
clf_random_forest.fit(X_train, y_train)
clf_ada_boost = AdaBoostClassifier(random_state=42, n_estimators=30)
clf_ada_boost.fit(X_train, y_train)
clf_gradient_boost = GradientBoostingClassifier(random_state=42, n_estimators=30)
clf_gradient_boost.fit(X_train, y_train)

acc_bagging = (clf_bagging.score(X_train, y_train), clf_bagging.score(X_test, y_test))
acc_bagging_50 = (
    clf_bagging_50.score(X_train, y_train),
    clf_bagging_50.score(X_test, y_test),
)
acc_pasting = (clf_pasting.score(X_train, y_train), clf_pasting.score(X_test, y_test))
acc_pasting_50 = (
    clf_pasting_50.score(X_train, y_train),
    clf_pasting_50.score(X_test, y_test),
)
acc_random_forest = (
    clf_random_forest.score(X_train, y_train),
    clf_random_forest.score(X_test, y_test),
)
acc_ada_boost = (
    clf_ada_boost.score(X_train, y_train),
    clf_ada_boost.score(X_test, y_test),
)
acc_gradient_boost = (
    clf_gradient_boost.score(X_train, y_train),
    clf_gradient_boost.score(X_test, y_test),
)

acc_bag = [
    acc_bagging,
    acc_bagging_50,
    acc_pasting,
    acc_pasting_50,
    acc_random_forest,
    acc_ada_boost,
    acc_gradient_boost,
]

with open("acc_bag.pkl", "wb") as f:
    pickle.dump(acc_bag, f)

bag = [
    clf_bagging,
    clf_bagging_50,
    clf_pasting,
    clf_pasting_50,
    clf_random_forest,
    clf_ada_boost,
    clf_gradient_boost,
]
with open("bag.pkl", "wb") as f:
    pickle.dump(bag, f)

X_all_train, X_all_test, y_all_train, y_all_test = train_test_split(
    data_breast_cancer.data, data_breast_cancer.target, test_size=0.2, random_state=42
)

fea_clf = BaggingClassifier(
    DecisionTreeClassifier(),
    n_estimators=30,
    max_samples=0.5,
    max_features=2,
    bootstrap_features=False,
    random_state=42,
)
fea_clf.fit(X_all_train, y_all_train)

acc_fea = [
    fea_clf.score(X_all_train, y_all_train),
    fea_clf.score(X_all_test, y_all_test),
]

with open("acc_fea.pkl", "wb") as f:
    pickle.dump(acc_fea, f)

with open("fea.pkl", "wb") as f:
    pickle.dump([fea_clf], f)


feature_names = list(data_breast_cancer.feature_names)
ranking = []

for i in range(len(fea_clf.estimators_)):
    tree = fea_clf.estimators_[i]
    features_idx = fea_clf.estimators_features_[i]

    X_sub_train = X_all_train.iloc[:, features_idx]
    X_sub_test = X_all_test.iloc[:, features_idx]

    t_acc = tree.score(X_sub_train.values, y_all_train)
    v_acc = tree.score(X_sub_test.values, y_all_test)
    f_names = [feature_names[j] for j in features_idx]

    ranking.append([t_acc, v_acc, f_names])


df_rank = pd.DataFrame(ranking, columns=["train_acc", "test_acc", "features"])
df_rank.sort_values(by=["test_acc", "train_acc"], ascending=False, inplace=True)

with open("acc_fea_rank.pkl", "wb") as f:
    pickle.dump(df_rank, f)

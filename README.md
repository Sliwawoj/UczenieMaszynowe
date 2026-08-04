# Machine Learning Coursework

Practical solutions from a university **Machine Learning** course at **AGH University of Krakow** (4th semester, March–June 2026). The labs cover a full ML pipeline: from data acquisition and classical models (scikit-learn) to deep learning, computer vision, and reinforcement learning (PyTorch).

---

## Tech Stack

| Area | Tools |
|------|--------|
| Core | Python, NumPy, pandas, Matplotlib, seaborn |
| Classical ML | scikit-learn (classification, regression, SVM, trees, ensembles, clustering, PCA) |
| Deep Learning | PyTorch, torchvision (ConvNeXt), Optuna |
| CV & Augmentation | albumentations, torchmetrics |
| RL | Gymnasium / MinAtar (Breakout), Double DQN |
| Course utilities | [`umtools`](https://gitlab.kis.agh.edu.pl/um/umtools) (labs 09–11) |

---

## Repository Structure

```
lab01.py … lab11.py   # executable solutions for each lab
*.pdf / *.md          # original assignment briefs (Polish)
```

Each script is self-contained: it loads data, trains models, and writes the required artifacts (`.pkl`, `.png`, `.pt`, etc.).

---

## Labs Overview

### Lab 01 — Introduction & EDA
California Housing dataset: download & preprocess, exploratory visualization, correlation analysis, and train/test split.

**Topics:** data pipelines, pandas, Matplotlib, correlation, `train_test_split`

---

### Lab 02 — Classification
MNIST digit classification with Stochastic Gradient Descent and Support Vector Machines. Binary (digit “0”) and multiclass setups, accuracy, cross-validation, and confusion matrices.

**Topics:** SGD, SVC, OvA vs OvO, metrics, representative train/test splits

---

### Lab 03 — Regression
Synthetic polynomial regression. Comparison of linear regression, KNN (k = 3, 5), and polynomial models (degrees 2–5) using MSE on train and test sets.

**Topics:** bias–variance trade-off, overfitting, model complexity vs memory

---

### Lab 04 — Support Vector Machines
Linear SVM classification on Breast Cancer and Iris (with/without feature scaling), plus polynomial SVR with `Pipeline` and `GridSearchCV` hyperparameter tuning.

**Topics:** feature scaling, scikit-learn pipelines, GridSearchCV

---

### Lab 05 — Decision Trees
Decision tree classifiers (Breast Cancer) and regressors (synthetic data). Depth selection via F1 / MSE, tree visualization.

**Topics:** interpretability, depth vs overfitting, trees vs scaling sensitivity

---

### Lab 06 — Ensemble Methods
Voting (hard/soft), Bagging, Pasting, Random Forest, AdaBoost, and Gradient Boosting on Breast Cancer. Feature-subsample bagging with per-estimator accuracy ranking.

**Topics:** parallel vs sequential ensembles, voting strategies, feature sampling

---

### Lab 07 — Clustering
Unsupervised analysis on MNIST: K-Means (silhouette score for k = 6…12), confusion-based label mapping, and DBSCAN with distance-based `eps` selection.

**Topics:** silhouette score, K-Means, DBSCAN, high-dimensional clustering limits

---

### Lab 08 — Dimensionality Reduction
PCA to retain ≥90% variance (Breast Cancer, Iris) with and without standardization; feature-importance ranking from PCA components. Incremental PCA vs batch PCA on MNIST (reconstruction MSE).

**Topics:** PCA, StandardScaler, IncrementalPCA, compression quality

---

### Lab 09 — Dense Neural Networks (PyTorch)
Tensor operations (reshape, permute, broadcasting), gradient ascent with autograd, MLP training vs Random Forest, and a Titanic-style survival model (**SS Wisła**) with full tabular preprocessing.

**Topics:** autograd, `nn.Sequential`, AdamW, feature engineering, BCEWithLogitsLoss

---

### Lab 10 — Hyperparameter Optimization
Debugging failing MLP training (initialization / optimizer), regression with SGD vs Adam + mini-batches, Optuna search over MLP architecture on spiral data, and a custom `MiasteczkoNet` regressor.

**Topics:** weight init, batching, Optuna, device selection (CUDA / MPS / CPU)

---

### Lab 11 — Convolutional Networks & RL
Adversarial attacks on frozen ConvNeXt Tiny (optimize pixels, not weights), transfer learning for beer brand classification, multi-head localization (class + bbox + confidence), and a Double DQN agent for MinAtar Breakout.

**Topics:** adversarial examples, transfer learning, data augmentation, object localization, DQN / DDQN

---

## Skills Demonstrated

- End-to-end ML workflows (load → preprocess → train → evaluate → serialize)
- Classical supervised & unsupervised learning with scikit-learn
- Hyperparameter search (`GridSearchCV`, Optuna)
- Deep learning in PyTorch: custom modules, training loops, GPU/accelerator use
- Computer vision: transfer learning, augmentation, localization metrics (IoU, AUC)
- Reinforcement learning: experience replay, epsilon-greedy exploration, DDQN
- Tabular ML: missing values, outliers (IQR), encoding, standardization, leakage-aware pipelines

---

## How to Run

```bash
# Classical labs (01–08) — typical scientific Python stack
pip install numpy pandas scikit-learn matplotlib seaborn

# Deep learning labs (09–11)
pip install torch torchvision optuna albumentations torchmetrics
pip install git+https://gitlab.kis.agh.edu.pl/um/umtools.git

python lab01.py   # … through lab11.py
```

> Labs 09–11 expect the course helper package `umtools` and may require a GPU for reasonable training times (especially lab 11).

---

## Note

Assignment briefs are included for context. Solutions focus on correct, reproducible pipelines rather than production packaging.

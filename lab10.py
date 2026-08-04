import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import optuna
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from umtools.datasets import (
    make_regression,
    load_asteroid_data,
    make_spirals,
    load_miasteczko,
)

if torch.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


class AmazingNet(nn.Module):
    def __init__(self, activation_function, layer_count=2, input_dim=10, hidden_dim=64):
        super().__init__()
        self.activation_function = activation_function
        self.linears = nn.ModuleList()
        self.linears.append(nn.Linear(input_dim, hidden_dim))

        for _ in range(layer_count):
            layer = nn.Linear(hidden_dim, hidden_dim)
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
            self.linears.append(layer)

        self.linears.append(nn.Linear(hidden_dim, 1))

    def forward(self, x):
        for layer in self.linears[:-1]:
            x = layer(x)
            x = self.activation_function(x)
        x = self.linears[-1](x)
        return x


X1_np, y1_np = make_regression()
X1 = torch.FloatTensor(X1_np).to(device)
y1 = torch.FloatTensor(y1_np).view(-1, 1).to(device)

model1 = AmazingNet(activation_function=nn.ReLU(), layer_count=2).to(device)
optimizer1 = optim.Adam(model1.parameters(), lr=0.01)
criterion1 = nn.MSELoss()

for epoch in range(20):
    model1.train()
    optimizer1.zero_grad()
    loss1 = criterion1(model1(X1), y1)
    loss1.backward()
    optimizer1.step()

torch.save(model1.state_dict(), "model_fixed.pth")


class AsteroidProfiler(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


X2_np, y2_np = load_asteroid_data()
X2 = torch.FloatTensor(X2_np).view(-1, 1).to(device)
y2 = torch.FloatTensor(y2_np).view(-1, 1).to(device)

model_a = AsteroidProfiler().to(device)
optimizer_a = optim.SGD(model_a.parameters(), lr=0.01)
criterion2 = nn.MSELoss()

for epoch in range(500):
    optimizer_a.zero_grad()
    loss_a = criterion2(model_a(X2), y2)
    loss_a.backward()
    optimizer_a.step()

model_a.eval()
with torch.no_grad():
    predictions_a = model_a(X2).cpu().numpy()

plt.figure(figsize=(10, 6))
plt.scatter(X2_np, y2_np, alpha=0.4)
plt.plot(X2_np, predictions_a, color="red", linewidth=2)
plt.savefig("asteroid_prediction_1.png")
plt.close()

model_b = AsteroidProfiler().to(device)
optimizer_b = optim.Adam(model_b.parameters(), lr=0.005)
loader2 = DataLoader(TensorDataset(X2, y2), batch_size=32, shuffle=True)

for epoch in range(500):
    model_b.train()
    for batch_X, batch_y in loader2:
        optimizer_b.zero_grad()
        loss_b = criterion2(model_b(batch_X), batch_y)
        loss_b.backward()
        optimizer_b.step()

model_b.eval()
with torch.no_grad():
    predictions_b = model_b(X2).cpu().numpy()

plt.figure(figsize=(10, 6))
plt.scatter(X2_np, y2_np, alpha=0.4)
plt.plot(X2_np, predictions_b, color="green", linewidth=2)
plt.savefig("asteroid_prediction_2.png")
plt.close()

torch.save(model_b, "asteroid_profiler.pt")


class DynamicMLP(nn.Module):
    n_classes: int = 10

    def __init__(self, n_layers, hidden_dim, activation_function):
        super().__init__()
        layers = []
        in_dim = 2
        for _ in range(n_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(activation_function)
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, self.n_classes))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


URUCHOM_OPTUNE = False

if URUCHOM_OPTUNE:
    X3, y3 = make_spirals(n_samples=1000, noise=0.2, n_classes=10)
    X3 = torch.FloatTensor(X3).to(device)
    y3 = torch.LongTensor(y3).to(device)

    def objective(trial):
        n_layers = trial.suggest_int("n_layers", 1, 5)
        hidden_dim = trial.suggest_int("hidden_dim", 16, 128)
        act_name = trial.suggest_categorical("activation", ["ReLU", "Tanh", "Sigmoid"])
        opt_name = trial.suggest_categorical("optimizer", ["SGD", "Adam", "NAdam"])
        lr = trial.suggest_float("learning_rate", 1e-5, 1e-1, log=True)
        batch_size = trial.suggest_int("batch_size", 16, 128)

        act_fns = {"ReLU": nn.ReLU(), "Tanh": nn.Tanh(), "Sigmoid": nn.Sigmoid()}
        model = DynamicMLP(n_layers, hidden_dim, act_fns[act_name]).to(device)

        if opt_name == "SGD":
            optimizer = optim.SGD(model.parameters(), lr=lr)
        elif opt_name == "Adam":
            optimizer = optim.Adam(model.parameters(), lr=lr)
        elif opt_name == "NAdam":
            optimizer = optim.NAdam(model.parameters(), lr=lr)

        dataset = TensorDataset(X3, y3)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        criterion = nn.CrossEntropyLoss()

        model.train()
        for epoch in range(100):
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                loss = criterion(model(batch_X), batch_y)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            return criterion(model(X3), y3).item()

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=20)
    study.trials_dataframe().to_csv("study_results.csv")

    best_p = study.best_params
    act_fns = {"ReLU": nn.ReLU(), "Tanh": nn.Tanh(), "Sigmoid": nn.Sigmoid()}
    best_model = DynamicMLP(
        best_p["n_layers"], best_p["hidden_dim"], act_fns[best_p["activation"]]
    ).to(device)

    if best_p["optimizer"] == "SGD":
        best_opt = optim.SGD(best_model.parameters(), lr=best_p["learning_rate"])
    elif best_p["optimizer"] == "Adam":
        best_opt = optim.Adam(best_model.parameters(), lr=best_p["learning_rate"])
    else:
        best_opt = optim.NAdam(best_model.parameters(), lr=best_p["learning_rate"])

    criterion = nn.CrossEntropyLoss()

    best_model.train()
    for epoch in range(5000):
        best_opt.zero_grad()
        loss = criterion(best_model(X3), y3)
        loss.backward()
        best_opt.step()

    torch.save(best_model.state_dict(), "best_model.pth")


class MiasteczkoNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


X4_train, X4_test = load_miasteczko()
X4_train = np.array(X4_train)
X4_test = np.array(X4_test)

X4_train_features = X4_train[:, :-1]
y4_train_values = X4_train[:, -1]

scaler = StandardScaler()
X4_train_scaled = scaler.fit_transform(X4_train_features)
X4_test_scaled = scaler.transform(X4_test)

X_train_t = torch.FloatTensor(X4_train_scaled).to(device)
y_train_t = torch.FloatTensor(y4_train_values).view(-1, 1).to(device)

model4 = MiasteczkoNet(input_dim=X_train_t.shape[1]).to(device)
optimizer4 = optim.Adam(model4.parameters(), lr=0.005)
criterion4 = nn.MSELoss()

model4.train()
for epoch in range(1000):
    optimizer4.zero_grad()
    loss = criterion4(model4(X_train_t), y_train_t)
    loss.backward()
    optimizer4.step()

torch.save(model4, "miasteczko.pt")

df_test_scaled = pd.DataFrame(X4_test_scaled)
with open("ms_test.pkl", "wb") as f:
    pickle.dump(df_test_scaled, f)

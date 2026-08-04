import torch
from umtools.datasets import load_stream
import matplotlib.pyplot as plt
from umtools.datasets import load_noise
import pickle
from umtools.utils import save_image
from umtools.functions import Hill
from umtools.datasets import make_planar
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
import pandas as pd
import numpy as np
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from umtools.datasets import load_wisla

stream_np = load_stream()
stream = torch.FloatTensor(stream_np)

img_1 = stream[0:2500].reshape(50, 50)

img_2 = stream[2500:12500].reshape(100, 100)

img_3 = stream[12500:].reshape(50, 100, 5)

plt.figure(figsize=(20, 10))
plt.subplot(1, 3, 1)
plt.imshow(img_1, cmap="gray")
plt.subplot(1, 3, 2)
plt.imshow(img_2, cmap="gray")
plt.subplot(1, 3, 3)
plt.imshow(img_3[..., :3])
# plt.show()

with open("reshaped.pkl", "wb") as f:
    pickle.dump(img_3, f)

C_rows = img_1
C_cols = img_2
P_enc = img_3

P_enc_permuted = P_enc.permute(2, 0, 1)

P_permuted = C_rows.T @ P_enc_permuted @ C_cols

P = P_permuted.permute(1, 2, 0)


plt.figure(figsize=(10, 10))
plt.imshow(P[..., :3])
# plt.show()

with open("unencrypted.pkl", "wb") as f:
    pickle.dump(P, f)

noise = torch.FloatTensor(load_noise())

noise_expanded = noise.unsqueeze(-1)

P_denoised = P - noise_expanded

with open("denoised.pkl", "wb") as f:
    pickle.dump(P_denoised, f)

plt.figure(figsize=(10, 10))
plt.imshow(P_denoised[..., :3])
# plt.show()

alien_anomaly = P_denoised[:20, -20:, 3]

save_image(alien_anomaly.numpy(), "alien.png")

hill = Hill()

start = [1.5, -1.0]

pos = torch.tensor([1.5, -1.0], requires_grad=True)

max_height = 0

lr = 0.01

for step in range(100):
    h = hill(pos)

    if h.item() > max_height:
        max_height = h.item()

    h.backward()

    with torch.no_grad():
        pos += lr * pos.grad
    pos.grad.zero_()

with open("max_height.pkl", "wb") as f:
    pickle.dump([max_height], f)

hill = Hill()

results = []

lr = 0.01

for i in range(10):
    pos = torch.empty(2).uniform_(-5.0, 5.0)

    pos.requires_grad = True

    start_pos = pos.tolist()

    start_h = hill(pos).item()

    max_h = start_h

    for step in range(200):
        h = hill(pos)

        if h.item() > max_h:
            max_h = h.item()

        h.backward()

        with torch.no_grad():
            pos += lr * pos.grad

        pos.grad.zero_()

    results.append((start_pos, start_h, max_h))

with open("start_search.pkl", "wb") as f:
    pickle.dump(results, f)

X, y = make_planar()
X_t = torch.FloatTensor(X)
y_t = torch.LongTensor(y)

model = nn.Sequential(
    nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2)
)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

torch_losses = []

for epoch in range(200):
    optimizer.zero_grad()
    outputs = model(X_t)
    loss = criterion(outputs, y_t)
    loss.backward()
    optimizer.step()
    torch_losses.append(loss.item())

plt.figure()
plt.plot(torch_losses)
plt.savefig("torch_loss.png")
plt.close()

with open("torch_loss.pkl", "wb") as f:
    pickle.dump(torch_losses, f)

torch.save(model.state_dict(), "color_model.pt")

rf = RandomForestClassifier(n_estimators=0, warm_start=True, random_state=42)
sklearn_losses = []

for i in range(1, 41):
    rf.n_estimators += 5
    rf.fit(X, y)
    y_pred = rf.predict_proba(X)
    sklearn_losses.append(log_loss(y, y_pred))

plt.figure()
plt.plot(sklearn_losses)
plt.savefig("sklearn_loss.png")
plt.close()


train_df, test_df = load_wisla()

Q1 = train_df["oplata"].quantile(0.25)
Q3 = train_df["oplata"].quantile(0.75)
IQR = Q3 - Q1
train_df = train_df[train_df["oplata"] <= Q3 + 1.5 * IQR].copy()

y_train = train_df["przezycie"].values
train_df = train_df.drop(columns=["przezycie"])

train_df["tytul"] = train_df["pasazer"].str.split().str[0]
test_df["tytul"] = test_df["pasazer"].str.split().str[0]

num_cols = [
    "wiek",
    "rodzenstwo_malzonek",
    "rodzice_dzieci",
    "oplata",
    "wodka_wypita_ml",
    "cebula_w_bagazu_kg",
]
cat_cols = [
    "port_wsiadania",
    "strona_burty",
    "sny_przed_podroza",
    "ostatni_posilek",
    "frakcja_majonezowa",
    "tytul",
]

for col in num_cols:
    med = train_df[col].median()
    train_df[col] = train_df[col].fillna(med)
    test_df[col] = test_df[col].fillna(med)

for col in cat_cols:
    mod = train_df[col].mode()[0]
    train_df[col] = train_df[col].fillna(mod)
    test_df[col] = test_df[col].fillna(mod)

train_df["znajomosc_tekstow_disco_polo"] = train_df[
    "znajomosc_tekstow_disco_polo"
].astype(int)
test_df["znajomosc_tekstow_disco_polo"] = test_df[
    "znajomosc_tekstow_disco_polo"
].astype(int)

train_df = pd.get_dummies(train_df, columns=cat_cols)
test_df = pd.get_dummies(test_df, columns=cat_cols)

train_df, test_df = train_df.align(test_df, join="left", axis=1, fill_value=0)

train_df = train_df.drop(columns=["nr_pasazera", "pasazer"])
test_df = test_df.drop(columns=["nr_pasazera", "pasazer"])

scaler = StandardScaler()
train_df[num_cols] = scaler.fit_transform(train_df[num_cols])
test_df[num_cols] = scaler.transform(test_df[num_cols])

X_train_t = torch.FloatTensor(train_df.astype(float).values)
y_train_t = torch.FloatTensor(y_train.astype(float)).unsqueeze(1)
X_test_t = torch.FloatTensor(test_df.astype(float).values)

wisla_model = nn.Sequential(
    nn.Linear(X_train_t.shape[1], 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1),
)

criterion_w = nn.BCEWithLogitsLoss()
optimizer_w = torch.optim.AdamW(wisla_model.parameters(), lr=0.01)

for epoch in range(300):
    optimizer_w.zero_grad()
    out = wisla_model(X_train_t)
    loss = criterion_w(out, y_train_t)
    loss.backward()
    optimizer_w.step()

torch.save(wisla_model, "wisla.pt")

with open("wisla_test.pkl", "wb") as f:
    pickle.dump(X_test_t.numpy(), f)

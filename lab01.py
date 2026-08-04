import os
import tarfile
import urllib.request
import gzip, shutil
import pandas as pd

os.makedirs("data", exist_ok=True)
url = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.tgz"
housing_tgz_path = "data/housing.tgz"
housing_csv_gz_path = "data/housing.csv.gz"

if not os.path.exists(housing_csv_gz_path):
    urllib.request.urlretrieve(url, housing_tgz_path)
    with tarfile.open(housing_tgz_path) as tar:
        with tar.extractfile("housing.csv") as f_in, gzip.open(
            housing_csv_gz_path, "wb"
        ) as f_out:
            shutil.copyfileobj(f_in, f_out)
    os.remove(housing_tgz_path)

df = pd.read_csv(housing_csv_gz_path)

import matplotlib.pyplot as plt

df.hist(bins=50, figsize=(20, 15))
plt.savefig("obraz1.png")
plt.close()

df.plot(kind="scatter", x="longitude", y="latitude", alpha=0.1, figsize=(7, 4))
plt.savefig("obraz2.png")
plt.close()

df.plot(
    kind="scatter",
    x="longitude",
    y="latitude",
    alpha=0.4,
    figsize=(7, 3),
    colorbar=True,
    s=df["population"] / 100,
    label="population",
    c="median_house_value",
    cmap=plt.get_cmap("jet"),
)
plt.savefig("obraz3.png")
plt.close()


korelacja = (
    df.corr(numeric_only=True)["median_house_value"]
    .sort_values(ascending=False)
    .reset_index()
    .rename(
        columns={"index": "atrybut", "median_house_value": "wspolczynnik_korelacji"}
    )
)

korelacja.to_csv("korelacja.csv", index=False)


import seaborn as sns

sns.pairplot(df)
plt.show()

from sklearn.model_selection import train_test_split

train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)

print(
    "Korelacja (treningowy):\n",
    train_set.corr(numeric_only=True)["median_house_value"].sort_values(
        ascending=False
    ),
)
print(
    "Korelacja (testowy):\n",
    test_set.corr(numeric_only=True)["median_house_value"].sort_values(ascending=False),
)

train_set.to_pickle("train_set.pkl")
test_set.to_pickle("test_set.pkl")

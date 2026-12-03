import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

url = (
    "https://raw.githubusercontent.com/retieedra/CS156/"
    "2a910b92207ccfd22e1037b5c420f35a0ebacfdc/"
    "classes/16-dimensionality-reduction-1-pca/data/clothing_64x64.csv.gz"
)

data = pd.read_csv(url, compression="gzip", dtype=np.uint8)
y = data.pop("label").to_numpy()
X = data.to_numpy(dtype=np.float32) / 255
del data

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

with threadpool_limits(limits=2):
    pca = PCA(n_components=0.95, svd_solver="full").fit(X_train)
    scores = pca.transform(X_test)

print("Images:", len(X))
print("Components:", pca.n_components_)
print("Variance kept:", round(pca.explained_variance_ratio_.sum() * 100, 2), "%")

examples = np.concatenate([
    np.flatnonzero(y_test == label)[:2] for label in [0, 1]
])
counts = [1, 10, 50, pca.n_components_]

fig, axes = plt.subplots(4, 5, figsize=(12, 9))

for row, index in enumerate(examples):
    axes[row, 0].imshow(X_test[index].reshape(64, 64, 3))
    axes[row, 0].set_title("original")

    for column, count in enumerate(counts, start=1):
        image = pca.mean_ + scores[index, :count] @ pca.components_[:count]
        axes[row, column].imshow(
            np.clip(image.reshape(64, 64, 3), 0, 1)
        )
        axes[row, column].set_title(f"{count} components")

    for ax in axes[row]:
        ax.axis("off")

plt.tight_layout()
plt.show()

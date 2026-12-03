#picture importing!
import io
from urllib.request import urlopen
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from sklearn.decomposition import PCA

base = (
    "https://raw.githubusercontent.com/retieedra/CS156/"
    "76e4b53025278431c9129de7650b63bcd17bd70a/"
    "classes/16-dimensionality-reduction-1-pca/data/personal-images/"
)

files = pd.read_csv(base + "image_files.csv")["filename"]
images = []

for filename in files:
    with urlopen(base + "images/" + filename) as response:
        with Image.open(io.BytesIO(response.read())) as image:
            image = ImageOps.pad(
                image.convert("RGB"), (128, 128),
                method=Image.LANCZOS, color="black"
            )
            images.append(np.asarray(image).flatten())

X = np.array(images, dtype=np.float32) / 255

pca = PCA(n_components=0.95, svd_solver="full")
scores = pca.fit_transform(X)

print("Photos:", len(X))
print("Components:", pca.n_components_)
print("Variance kept:", round(pca.explained_variance_ratio_.sum() * 100, 2), "%")

counts = [1, 3, 6, pca.n_components_]
fig, axes = plt.subplots(4, 5, figsize=(12, 9))

for row, index in enumerate([0, 2, 8, 10]):
    axes[row, 0].imshow(X[index].reshape(128, 128, 3))
    axes[row, 0].set_title("original")

    for column, count in enumerate(counts, start=1):
        image = pca.mean_ + scores[index, :count] @ pca.components_[:count]
        axes[row, column].imshow(
            np.clip(image.reshape(128, 128, 3), 0, 1)
        )
        axes[row, column].set_title(f"{count} components")

    for ax in axes[row]:
        ax.axis("off")

plt.tight_layout()
plt.show()

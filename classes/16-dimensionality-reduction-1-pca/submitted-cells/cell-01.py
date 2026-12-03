import numpy as np
import matplotlib.pyplot as plt

def pca_factorization(data, n_components=2):
    data = np.array(data, dtype=float)
    mean = data.mean(axis=0)
    centered = data - mean
    covariance = centered.T @ centered / len(data)

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    for column in range(eigenvectors.shape[1]):
        if eigenvectors[0, column] < 0:
            eigenvectors[:, column] *= -1

    reduced = centered @ eigenvectors[:, :n_components]
    variance_kept = eigenvalues[:n_components].sum() / eigenvalues.sum()

    print("Mean:\n", mean)
    print("\nCentered grades:\n", centered)
    print("\nCovariance:\n", covariance)
    print("\nEigenvalues:\n", np.round(eigenvalues, 4))
    print("\nEigenvectors:\n", np.round(eigenvectors, 4))
    print("\nReduced data:\n", np.round(reduced, 4))
    print("\nVariance kept:", round(variance_kept * 100, 2), "%")

    return reduced

grades = np.array([
    [5, 3, 5],
    [5, 5, 1],
    [3, 3, 3],
    [3, 3, 5],
    [1, 1, 1]
])

reduced = pca_factorization(grades)

fig = plt.figure(figsize=(11, 5))

ax1 = fig.add_subplot(121, projection="3d")
ax1.scatter(grades[:, 0], grades[:, 1], grades[:, 2], s=70)
ax1.set_xlabel("Math")
ax1.set_ylabel("English")
ax1.set_zlabel("Art")
ax1.set_title("Original grades")

ax2 = fig.add_subplot(122)
ax2.scatter(reduced[:, 0], reduced[:, 1], s=70)
ax2.set_xlabel("PC1")
ax2.set_ylabel("PC2")
ax2.set_title("PCA: 97.17% variance kept")
ax2.grid(alpha=0.3)

for i in range(len(grades)):
    ax1.text(*grades[i], f" student {i + 1}")
    ax2.annotate(f"student {i + 1}", reduced[i],
                 xytext=(5, 5), textcoords="offset points")

plt.tight_layout()
plt.show()

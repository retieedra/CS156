import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets, svm
from sklearn.metrics.pairwise import linear_kernel


def plot_data(X, y, title):
    plt.figure()
    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=y,
        zorder=10,
        cmap=plt.cm.Paired,
        edgecolor='k',
        s=20)

    plt.axis('tight')
    plt.title(title)


def plot_decision(XX, YY, Z):
    Z = Z.reshape(XX.shape)
    plt.pcolormesh(XX, YY, Z > 0, cmap=plt.cm.Paired)
    plt.contour(
        XX,
        YY,
        Z,
        colors=['k', 'k', 'k'],
        linestyles=['--', '-', '--'],
        levels=[-1, 0, 1])


iris = datasets.load_iris()
X = iris.data
y = iris.target

# Three classes, let's discard one
X = X[y != 0, :2]
y = y[y != 0]

# Build a grid of data points to test
(x_min, y_min) = X.min(axis=0)
(x_max, y_max) = X.max(axis=0)

XX, YY = np.mgrid[x_min:x_max:200j, y_min:y_max:200j]
X_test = np.c_[XX.ravel(), YY.ravel()]

# fit the model
kernel = linear_kernel
clf = svm.SVC(kernel='linear', gamma=10)
clf.fit(X, y)

# The scikit decision function
Z_scikit = clf.decision_function(X_test)
plot_data(X, y, "Scikit-learn")
plot_decision(XX, YY, Z_scikit)

# Pull out the data that we need:
dual_coefficients = clf.dual_coef_
coefficients = clf.coef_
support_vectors = clf.support_vectors_
intercept = clf.intercept_

print(X)
print(w)
print(intercept)

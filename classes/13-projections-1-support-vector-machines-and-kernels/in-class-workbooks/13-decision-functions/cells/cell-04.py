# Create a toy dataset:
[X,y] = datasets.make_circles(n_samples=1000, shuffle=True, noise=0.07, random_state=None, factor=0.5)

# Build a grid of data points to test
(x_min, y_min) = X.min(axis=0)
(x_max, y_max) = X.max(axis=0)

# plot_data(X,y,"nonlinear example")
clf = svm.SVC(kernel='poly', degree=2)
clf.fit(X, y)

xx, yy = np.mgrid[x_min:x_max:200j, y_min:y_max:200j]
Z = clf.decision_function(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.imshow(Z, interpolation='nearest',
           extent=(xx.min(), xx.max(), yy.min(), yy.max()), aspect='auto',
           origin='lower', cmap=plt.cm.PuOr_r)
contours = plt.contour(xx, yy, Z, levels=[0], linewidths=2,
                       linestyles='dashed')
plt.scatter(X[:, 0], X[:, 1], s=30, c=y, cmap=plt.cm.Paired,
            edgecolors='k')
plt.gca().set_aspect('equal', adjustable='box')
plt.title('Nonlinearly-separable example')
plt.show()

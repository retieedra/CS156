x_data, y_data = datasets.make_circles(n_samples=500, noise=0.15, factor=0.6)

plt.scatter(x_data[:, 0], x_data[:, 1], c=y_data)
plt.show()

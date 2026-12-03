x_data = np.random.uniform(low=0, high=4, size=(100, 2))
y_data = np.sin(x_data[:, 0]) * np.cos(x_data[:, 1])
y_data = y_data + np.random.randn(100) * 0.05
plt.scatter(x_data[:, 0], x_data[:, 1], c=y_data, cmap="Blues", vmin=-1, vmax=1)
plt.colorbar(ticks=np.linspace(-1, 1, 11))
plt.ylabel("Feature 1")
plt.xlabel("Feature 0")
plt.show()

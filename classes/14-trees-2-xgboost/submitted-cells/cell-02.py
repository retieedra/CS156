# creating 100 observations and plot them
x = np.random.uniform(0, 10, size=(100,))
y = np.sin(x) + np.random.rand(100) * 0.1

fig, ax = plt.subplots(figsize=(7, 0.5))
scatter = ax.scatter(x, np.zeros_like(x), c=y, cmap="Blues", vmin=-1, vmax=1)
ax.set_yticks([])
fig.colorbar(scatter, ax=ax, aspect=2)
plt.show()

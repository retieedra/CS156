plt.imshow(data_scaled[0:1, :] @ pca.components_[:8, :].T, cmap="Greys_r", vmin=-2, vmax=2)
plt.yticks([])
plt.show()

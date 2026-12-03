reconstruction = x_reduced_pca[EXAMPLE_NUMBER][0] * pca.components_[0] + x_reduced_pca[EXAMPLE_NUMBER][0] * pca.components_[1]
reconstruction = reconstruction + pca.mean_
plt.imshow(reconstruction.reshape(8, 8), cmap="Greys", vmin=0, vmax=1)
plt.colorbar()
plt.show()

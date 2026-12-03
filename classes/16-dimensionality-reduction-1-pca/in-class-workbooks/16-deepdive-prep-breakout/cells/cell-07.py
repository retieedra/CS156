plt.imshow(data_scaled[0:1, :] @ pca.components_.T, cmap="Greys_r", vmin=-2, vmax=2)
plt.yticks([])
plt.title("Output of dot product")
plt.show()

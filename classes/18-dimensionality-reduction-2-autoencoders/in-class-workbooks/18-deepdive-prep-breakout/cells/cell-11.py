print(pca.components_.shape)

fig, ax = plt.subplots(figsize=(16, 6), ncols=2)

img0 = ax[0].imshow((pca.components_[0] + pca.mean_).reshape(8, 8), cmap="Greys", vmin=0, vmax=1)
fig.colorbar(img0, ax=ax[0])
img1 = ax[1].imshow((pca.components_[1] + pca.mean_).reshape(8, 8), cmap="Greys", vmin=0, vmax=1)
fig.colorbar(img0, ax=ax[1])
plt.show()

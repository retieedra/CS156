fig, ax = plt.subplots(figsize=(12, 6), ncols=2)

scatter = ax[0].scatter(x_reduced_autoencoder[:, 0], x_reduced_autoencoder[:, 1], c=y_data, cmap="Set2")
ax[0].legend(handles=scatter.legend_elements()[0], labels=list(digits['target_names']))
ax[0].set_title("Autoencoder")

scatter = ax[1].scatter(x_reduced_pca[:, 0], x_reduced_pca[:, 1], c=y_data, cmap="Set2")
ax[1].legend(handles=scatter.legend_elements()[0], labels=list(digits['target_names']))
ax[1].set_title("PCA")
plt.show()

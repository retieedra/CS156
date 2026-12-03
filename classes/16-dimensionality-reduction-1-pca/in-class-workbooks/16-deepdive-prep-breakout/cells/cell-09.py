dot_products = data_scaled[0:1, :] @ pca.components_.T
fig, ax = plt.subplots(nrows=8, ncols=8, figsize=(15, 15))

for i in range(8):
    for j in range(8):
        n_components = i*8 + j + 1
        reconstruct = dot_products[:, :n_components] @ pca.components_[:n_components, :]
        reconstruct = scaler.inverse_transform(reconstruct)
        
        ax[i, j].imshow(reconstruct.reshape(8, 8), cmap="Greys_r", vmin=0, vmax=16)
        ax[i, j].set_title(f"{n_components} components")
        ax[i, j].set_xticks([])
        ax[i, j].set_yticks([])

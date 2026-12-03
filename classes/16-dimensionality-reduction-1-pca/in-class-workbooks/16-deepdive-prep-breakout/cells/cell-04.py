fig, ax = plt.subplots(nrows=8, ncols=8, figsize=(15, 15))

for i in range(8):
    for j in range(8):
        ax[i, j].imshow(eig_vecs[i*8 + j].reshape(8, 8), cmap="Greys_r", vmin=-1, vmax=1)
        ax[i, j].set_title("{:.4f}".format(variances[i*8 + j]))
        ax[i, j].set_xticks([])
        ax[i, j].set_yticks([])

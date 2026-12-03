fig, ax = plt.subplots(nrows=8, ncols=8, figsize=(25, 25))

for i in range(8):
    for j in range(8):
        ax[i, j].imshow(activations['conv1'][0, :, :, j + 8*i], cmap="Greys")
        ax[i, j].set_title(f"Channel no {j + 8*i}")

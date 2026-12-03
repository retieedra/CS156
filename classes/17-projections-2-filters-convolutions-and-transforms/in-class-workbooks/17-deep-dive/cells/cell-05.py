fig, ax = plt.subplots(nrows=16, ncols=16, figsize=(27, 25))

for i in range(16):
    for j in range(16):
        ax[i, j].imshow(activations['block3_0'][0, :, :, j + 8*i], cmap="Greys")
        ax[i, j].set_title(f"Channel no {j + 8*i}")

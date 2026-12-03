template = face[300:365, 670:750]
template -= template.mean()

plt.imshow(template, cmap="Greys")
plt.colorbar()

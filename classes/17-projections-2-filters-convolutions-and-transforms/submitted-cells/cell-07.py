# fill in here

horizontal_edges = horizontal_edges
vertical_kernel = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]])

gradient = np.sqrt(horizontal_edges**2 + vertical_edges**2)

plt.imshow(gradient, cmap="Greys")
plt.colorbar()
plt.show()
# visualize here

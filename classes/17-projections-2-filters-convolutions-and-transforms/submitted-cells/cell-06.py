horizontal_kernel = np.array([
    [1, 2, 1],
    [0, 0, 0],
    [-1, -2, -1]
])

horizontal_edges = signal.correlate2d(
    face, horizontal_kernel, boundary='symm', mode='same'
)

plt.imshow(horizontal_edges, cmap="Greys")
plt.colorbar()
plt.show()

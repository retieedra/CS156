def modified_loss(params, xs, ys, alpha=1e-2):
    return nll(params, xs, ys) + alpha * l2_norm(params, xs, ys)

# Uncomment the next line when asked
# x_data, y_data = generate_dataset(NUM_DATAPOINTS)

fig, ax = plt.subplots(ncols=3, figsize=(14, 3))
plot_mesh(fig, ax[0], nll, x_data, y_data, cmap="Blues_r")
plot_mesh(fig, ax[1], l2_norm, x_data, y_data, show_true=False, cmap="Greys_r")
plot_mesh(fig, ax[2], modified_loss, x_data, y_data, cmap="Purples_r")
plt.show()

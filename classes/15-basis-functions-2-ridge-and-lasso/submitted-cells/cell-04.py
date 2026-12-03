@jax.jit
def l2_norm(params, xs, ys):
    beta_0 = params["beta_0"]
    beta_1 = params["beta_1"]
    # norm = ...  # Fill this in, keep it simple!
    return norm

fig, ax = plt.subplots()
plot_mesh(fig, ax, l2_norm, x_data, y_data, show_true=False, cmap="Greys_r")
plt.show()

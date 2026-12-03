import jax
import jax.numpy as jnp

# Btw, this function is partly the answer to the extension question in pre-class
def likelihood(params, xs, ys):
    logit = params["beta_0"] + params["beta_1"] * xs
    probs = jax.nn.sigmoid(logit)
    likelihood = ys * jnp.log(probs) + (1 - ys) * jnp.log(1 - probs) 
    return jnp.sum(likelihood)

beta0_s = np.linspace(-5.5, -4.5, 100)
beta1_s = np.linspace(2.5, 3.5, 100)
mesh_b0, mesh_b1 = np.meshgrid(beta0_s, beta1_s)
params = {"beta_0": mesh_b0.flatten(), "beta_1": mesh_b1.flatten()}

batched_ll = jax.vmap(likelihood, in_axes=(0, None, None))
mesh_y = batched_ll(params, x_data, y_data).reshape(100, 100)

plt.contourf(mesh_b0, mesh_b1, mesh_y, levels=50, cmap="Blues_r")
plt.colorbar()
plt.gca().set_aspect(1.0)
plt.xlabel("Beta0")
plt.ylabel("Beta1")

max_arg = np.argmax(mesh_y)
max_x, max_y = mesh_b0.flatten()[max_arg], mesh_b1.flatten()[max_arg]
plt.scatter(max_x, max_y, marker="x", label="MLE")
plt.scatter(-5, 3, marker="x", label="True Value")
plt.title("(Data version: {:d}) MLE Estimate: beta0={:.2f}, beta1={:.2f}".format(data_version, max_x, max_y))
plt.legend()
plt.show()

import jax
import jax.numpy as jnp

from importlib.metadata import version
print(version("jax"))

@jax.jit
def nll(params, xs, ys):
    logit = params["beta_0"] + params["beta_1"] * xs
    probs = jax.nn.sigmoid(logit)
    likelihood = ys * jnp.log(probs) + (1 - ys) * jnp.log(1 - probs) 
    # Note we take the average then negative, NOT the sum. 
    return -jnp.mean(likelihood)

fig, ax = plt.subplots()
plot_mesh(fig, ax, nll, x_data, y_data, cmap="Blues_r")
plt.show()

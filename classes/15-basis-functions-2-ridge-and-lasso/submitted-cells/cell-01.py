## Feel free to skip this cell to the next one.
%pip install jax[cpu]
import numpy as np
from sklearn import metrics
import matplotlib.pyplot as plt

## Plotting Helper
def plot_mesh(fig, ax, fn,
    x_data, y_data,
    x_range=(-6, -2), 
    y_range=(0, 4), 
    N=20, 
    cmap="Blues_r", 
    show_true=True):

    beta0_s = np.linspace(*x_range, N)
    beta1_s = np.linspace(*y_range, N)
    mesh_b0, mesh_b1 = np.meshgrid(beta0_s, beta1_s)
    params = {"beta_0": mesh_b0.flatten(), "beta_1": mesh_b1.flatten()}

    batched_ll = jax.vmap(fn, in_axes=(0, None, None))
    mesh_y = batched_ll(params, x_data, y_data).reshape(N, N)

    contour = ax.contourf(mesh_b0, mesh_b1, mesh_y, levels=50, cmap=cmap)
    fig.colorbar(contour, ax=ax)
    ax.set_xlabel("Beta0")
    ax.set_ylabel("Beta1")

    min_arg = np.argmin(mesh_y)
    min_x, min_y = mesh_b0.flatten()[min_arg], mesh_b1.flatten()[min_arg]
    ax.scatter(min_x, min_y, marker="x", label="Estimated Minimum")

    if show_true:
        ax.scatter(-5, 3, marker="x", label="True Value")

    ax.set_title("Estimate: beta0={:.2f}, beta1={:.2f}".format(min_x, min_y))
    ax.legend()

## Data helper
def sigmoid(x):
    return np.exp(x) / (1 + np.exp(x))

def generate_data(x):
    a = 3  #beta_1
    b = -5  #beta_0
    prob = sigmoid(a*x+b)
    return np.random.uniform() < prob

def generate_dataset(N):
    x_data = np.random.uniform(high=3, size=N)
    y_data = [generate_data(x) for x in x_data]
    y_data = np.array(y_data, dtype=np.float32)
    return x_data, y_data

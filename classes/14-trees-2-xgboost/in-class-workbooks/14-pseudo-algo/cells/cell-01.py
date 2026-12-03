import numpy as np
from sklearn import metrics, inspection, datasets
from matplotlib import pyplot as plt

x = np.random.uniform(0, 10, size=(100,))
y = np.sin(x) + np.random.rand(100) * 0.1

fig, ax = plt.subplots(figsize=(7, 0.5))
scatter = ax.scatter(x, np.zeros_like(x), c=y, cmap="Blues", vmin=-1, vmax=1)
ax.set_yticks([])
fig.colorbar(scatter, ax=ax, aspect=2)
plt.show()

# create an array of zeros with same shape as x
preds_y0 = np.full(x.shape, 0)

def loss(y_true, y_pred):
    return (y_true - y_pred) ** 2

mse_loss = loss(y, preds_y0)

def grad_loss(y_true, y_pred):
    return 2 * (y_true - y_pred)

# The derivative is just 2 for all x values
# so we create an array of 2s with same shape as x
def grad_grad_loss(y_true, y_pred):
    return np.full(y_pred.shape, 2)

# XGBoost defaults for regularization params
lambd = 1
gamma = 0

# this computes the score, as introduced in the reading. Skim this.
def leaf_score(leaf_true_ys, leaf_pred_ys):
    numerator = np.sum(grad_loss(leaf_true_ys, leaf_pred_ys)**2)
    denominator = np.sum(grad_grad_loss(leaf_true_ys, leaf_pred_ys)**2)
    return numerator / (denominator + lambd)
 

# You only need to use this function directly to solve this question:
def gain(x, y, preds, threshold):
    # The threshold should be a real valued number
    left_mask = x <= threshold
    right_mask = x >= threshold

    left_child = leaf_score(y[left_mask], preds[left_mask])
    right_child = leaf_score(y[right_mask], preds[right_mask])
    parent = leaf_score(y, preds)
    gain = 0.5 * (left_child + right_child - parent) - gamma
    return gain

# Here's a sample way to use this function

# gain(x, y, preds_y0, threshold=5)

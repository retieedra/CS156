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

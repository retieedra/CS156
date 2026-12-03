def grad_loss(y_true, y_pred):
    return 2 * (y_true - y_pred)

# The derivative is just 2 for all x values
# so we create an array of 2s with same shape as x
def grad_grad_loss(y_true, y_pred):
    return np.full(y_pred.shape, 2)

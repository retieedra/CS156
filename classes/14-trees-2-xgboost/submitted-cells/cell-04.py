def loss(y_true, y_pred):
    return (y_true - y_pred) ** 2

mse_loss = loss(y, preds_y0)

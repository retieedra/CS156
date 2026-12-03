# We now define a simple neural network forward pass.
# Note that data is a matrix with axes [batch, features]
def predict_fn(params, X):
    X0 = X
    # remember, * is an elementwise multiply, whereas @ is a matrix multiply.
    X1 = jax.nn.relu(X0 @ params["layer_1"]["W"] + params["layer_1"]["b"])
    X2 = jax.nn.relu(X1 @ params["layer_2"]["W"] + params["layer_2"]["b"])
    # We apply the sigmoid activation to the final layer to get values in 0 to 1.
    X3 = X2 @ params["layer_3"]["W"] + params["layer_3"]["b"]
    return jax.nn.sigmoid(X3)[:, 0]


# We define a loss function. This is binary cross entropy.
# It returns 0 when all predictions are perfect.
def loss_fn(params, X, Y):
    pred_Y = predict_fn(params, X)
    loss = -(Y * jnp.log(pred_Y) + (1 - Y) * jnp.log(1 - pred_Y))
    return jnp.mean(loss)

step_size = 0.01
total_steps = 3000

for i in range(total_steps):
    # We sample a batch of size 30 from the full dataset, to compute gradients on.
    idxs = np.random.randint(low=0, high=500, size=30)
    x_batch, y_batch = x_data[idxs], y_data[idxs]
    # Remember, we compute gradients of the *first* argument, which is params.
    grad = grad_loss_fn(params, x_batch, y_batch)

    # JAX comes with a core concept called PyTrees: any nested Python structure (e.g.
    # lists of lists, dicts of dicts) can be seen as a "tree" with "leaves". In this case,
    # we have a nested dictionary, with "array" leaves. Remember from PCW that `grad` is 
    # a tree with the same structure as `params`. `tree_map` allows us to directly apply
    # a function to each pair of leaves across two trees.

    # In this case, we want to subtract a scaled version of each gradient from its corresponding
    # parameter. Unfortunately this is broken, so the loss goes *up* instead!

    # TODO: fix the following line of code so the loss goes *down*.
    params = jax.tree_util.tree_map(lambda p, g: p + step_size * g, params, grad)  # UNCOMMENT

    # We print the accuracy and loss every 100 steps
    if i % 100 == 0:
        preds = predict_fn(params, x_data)
        accuracy = metrics.accuracy_score(y_data, preds > 0.5)
        loss_val = loss_fn(params, x_data, y_data)
        print("Step:", i, "Accuracy:", accuracy, "Loss:", loss_val)

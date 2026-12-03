input_dim = 2
hidden_dim = 8
output_dim = 1

params = {
    "layer_1": {
        "W": np.random.normal(size=(input_dim, hidden_dim)),
        "b": np.random.normal(size=(hidden_dim,)),
    },
    "layer_2": {
        "W": np.random.normal(size=(hidden_dim, hidden_dim)),
        "b": np.random.normal(size=(hidden_dim,)),
    },
    "layer_3": {
        "W": np.random.normal(size=(hidden_dim, output_dim)),
        "b": np.random.normal(size=(output_dim,)),
    },
}

plot_decision_surface(params)

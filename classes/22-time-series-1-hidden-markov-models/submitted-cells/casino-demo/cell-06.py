hmm = CategoricalHMM(num_states, num_emissions, num_classes,
                     transition_matrix_stickiness=10.0)

key = jr.PRNGKey(0)
init_params, props = hmm.initialize(key)

print("Randomly initialized parameters")
print_params(init_params)

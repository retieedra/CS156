sgd_key = jr.PRNGKey(0)
sgd_params, sgd_losses = hmm.fit_sgd(init_params,
                                     props,
                                     batch_emissions,
                                     optimizer=optax.sgd(learning_rate=0.025, momentum=0.95),
                                     batch_size=2,
                                     num_epochs=10,
                                     key=sgd_key)

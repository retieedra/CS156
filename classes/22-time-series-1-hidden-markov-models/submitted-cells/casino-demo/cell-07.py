fbgd_key = jr.PRNGKey(0)
fbgd_params, fbgd_losses = hmm.fit_sgd(init_params,
                                       props,
                                       batch_emissions,
                                       optimizer=optax.sgd(learning_rate=0.025, momentum=0.95),
                                       batch_size=num_batches,
                                       num_epochs=500,
                                       key=fbgd_key)

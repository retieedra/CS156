key = jr.PRNGKey(0)
em_params, log_probs = hmm.fit_em(init_params,
                                  props,
                                  batch_emissions,
                                  num_iters=500)

adam_key = jr.PRNGKey(0)
adam_learning_rates = [0.001, 0.01, 0.1, 0.25, 0.5]
adam_results = dict()
for lr in adam_learning_rates:
    print(f"Training with Adam, learning rate = {lr} (running 5 epochs for speed)... ")
    this_key, adam_key = jr.split(adam_key)
    these_params, these_losses = hmm.fit_sgd(init_params,
                                             props,
                                             batch_emissions,
                                             optimizer=optax.adam(learning_rate=lr),
                                             batch_size=2,
                                             num_epochs=5,  # Reduced from 500 to 5
                                             key=this_key)
    adam_results[lr] = (these_params, these_losses)
print("Hyperparameter tuning completed!")

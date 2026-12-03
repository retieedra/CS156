# Compute the "losses" from EM
em_losses = -log_probs / batch_emissions.size

# Compute the loss if you used the parameters that generated the data
true_loss = vmap(partial(hmm.marginal_log_prob, params))(batch_emissions).sum()
true_loss += hmm.log_prior(params)
true_loss = -true_loss / batch_emissions.size

# Plot the learning curves
plt.plot(fbgd_losses, label="full batch GD")
plt.plot(sgd_losses, label="SGD (m.b. size=2)")
for lr, (_, adam_losses) in adam_results.items():
    plt.plot(adam_losses, label=f"Adam (m.b. size=2, lr={lr})")
# plt.plot(adam_losses, label="Adam (mini-batch size = 2)")
plt.plot(em_losses, label="EM", color='k')
plt.axhline(true_loss, color='k', linestyle=':', label="True Params")
plt.legend()
plt.xlim(-10, 500)
plt.xlabel("epoch")
plt.ylabel("loss")
_ = plt.title("Learning Curve Comparison")

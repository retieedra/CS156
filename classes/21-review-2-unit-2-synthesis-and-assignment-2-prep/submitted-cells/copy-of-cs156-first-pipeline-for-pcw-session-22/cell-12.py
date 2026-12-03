# average each epoch's loss across the folds
ffn_train_loss = np.mean(
    [history["loss"] for history in ffn_histories],
    axis=0
)

ffn_val_loss = np.mean(
    [history["val_loss"] for history in ffn_histories],
    axis=0
)

dropout_train_loss = np.mean(
    [history["loss"] for history in dropout_histories],
    axis=0
)

dropout_val_loss = np.mean(
    [history["val_loss"] for history in dropout_histories],
    axis=0
)

epochs = range(1, 21)

fig, axes = plt.subplots(
    ncols=2,
    figsize=(12, 4),
    sharex=True,
    sharey=True
)

axes[0].plot(epochs, ffn_train_loss, label="training")
axes[0].plot(epochs, ffn_val_loss, label="validation")
axes[0].set_title("ffn")

axes[1].plot(epochs, dropout_train_loss, label="training")
axes[1].plot(epochs, dropout_val_loss, label="validation")
axes[1].set_title("ffn with dropout")

for ax in axes:
    ax.set_xlabel("epoch")
    ax.set_ylabel("mean cross-entropy loss")
    ax.legend()

plt.tight_layout()
plt.show()

model_predictions = [
    ("majority baseline", baseline_predictions),
    ("logistic regression", linear_predictions),
    ("ffn", ffn_predictions),
    ("ffn with dropout", dropout_predictions)
]

fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(10, 8))

# use the same colour scale for all four matrices
largest_class = pd.Series(actual_scores).value_counts().max()

for ax, (name, predictions) in zip(axes.flat, model_predictions):
    confusion_mat = metrics.confusion_matrix(
        actual_scores,
        predictions,
        labels=[2, 3, 4]
    )

    sns.heatmap(
        confusion_mat,
        square=True,
        annot=True,
        fmt="d",
        cbar=False,
        vmin=0,
        vmax=largest_class,
        xticklabels=[2, 3, 4],
        yticklabels=[2, 3, 4],
        ax=ax
    )

    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(name)

plt.tight_layout()
plt.show()

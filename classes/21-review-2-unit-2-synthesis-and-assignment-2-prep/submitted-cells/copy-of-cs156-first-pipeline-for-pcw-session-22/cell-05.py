# keep similar score proportions across five folds
kfold = model_selection.StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

splits = []

for training, test in kfold.split(X, y):
    # reserve validation data within the training portion
    train, validation = model_selection.train_test_split(
        training,
        test_size=0.2,
        stratify=y[training],
        random_state=42
    )

    # every model will use these same row numbers
    splits.append((train, validation, test))

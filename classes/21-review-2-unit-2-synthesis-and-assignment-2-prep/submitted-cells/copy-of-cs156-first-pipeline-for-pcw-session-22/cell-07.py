# model 1: logistic regression

actual_scores = []
baseline_predictions = []
linear_predictions = []

for train, validation, test in splits:
    x_train = X[train]
    y_train = y[train]
    x_test = X[test]
    y_test = y[test]

    # the baseline predicts the most common training score
    majority_score = pd.Series(y_train).mode()[0]
    baseline_predictions.extend([majority_score] * len(y_test))

    linear_clf = linear_model.LogisticRegression()
    linear_clf.fit(x_train, y_train)

    linear_preds = linear_clf.predict(x_test)

    # collect predictions from the held-out folds
    linear_predictions.extend(linear_preds)
    actual_scores.extend(y_test)

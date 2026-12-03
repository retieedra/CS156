# show precision, recall and f1 for each score
def evaluate_model(actual, predictions, name):
    print(name)
    print(metrics.classification_report(
        actual, predictions, labels=[2, 3, 4], zero_division=0
    ))
    return {
        "model": name,
        "accuracy": metrics.accuracy_score(actual, predictions)
    }

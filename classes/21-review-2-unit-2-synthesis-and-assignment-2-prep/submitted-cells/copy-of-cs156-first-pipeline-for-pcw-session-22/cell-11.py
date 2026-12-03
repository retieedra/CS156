results = []

# evaluate every model using the same function
for name, predictions in model_predictions:
    result = evaluate_model(actual_scores, predictions, name)
    results.append(result)

comparison = pd.DataFrame(results)

print("model comparison")
print(comparison.round(3))

model_naive = MultinomialNB()
model_naive.fit(data_vec, labels)
print("True Labels:", labels)
print("Predictions:", model_naive.predict(data_vec))

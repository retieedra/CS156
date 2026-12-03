from sklearn.linear_model import LogisticRegression, RidgeClassifier

logistic_params = []
ridge_params = []

for i in range(50):
    x_data, y_data = generate_dataset(NUM_DATAPOINTS)
    x = x_data.reshape(-1, 1)

    logistic = LogisticRegression(penalty=None, max_iter=1000)
    ridge = RidgeClassifier(alpha=0.01)

    logistic.fit(x, y_data)
    ridge.fit(x, y_data)

    logistic_params.append([logistic.intercept_[0], logistic.coef_[0, 0]])
    ridge_params.append([
    np.ravel(ridge.intercept_)[0],
    ridge.coef_.ravel()[0]
])

logistic_params = np.array(logistic_params)
ridge_params = np.array(ridge_params)

plt.scatter(logistic_params[:, 0], logistic_params[:, 1])
plt.xlabel("intercept")
plt.ylabel("slope")
plt.show()

plt.scatter(ridge_params[:, 0], ridge_params[:, 1])
plt.xlabel("intercept")
plt.ylabel("slope")
plt.show()

print(np.var(logistic_params, axis=0, ddof=1))
print(np.var(ridge_params, axis=0, ddof=1))

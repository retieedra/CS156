# predict temperatures at the observed times
predictions = regr.predict(x)

# add up the squared prediction errors
total_squared_error = 0
count = 0

for actual, predicted in zip(weights, predictions):
    error = actual[0] - predicted[0]
    total_squared_error += error ** 2
    count += 1

# average the squared errors
mse = total_squared_error / count

# take the square root to express the error in degrees celsius
rmse = mse ** 0.5

print("mse:", mse)
print("rmse:", rmse, "°C")

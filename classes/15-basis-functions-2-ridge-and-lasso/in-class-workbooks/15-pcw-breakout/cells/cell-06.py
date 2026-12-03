
# Generate continuous time values across a 24-hour day for smooth plotting
all_x = np.linspace(0, 1440, 1000).reshape(-1, 1)

# Transform continuous grid to RBF representation and predict
sigma = 10943.0
expanded_x = rbf_kernel(all_x, centers, gamma=1.0 / sigma)
all_y = regr.predict(expanded_x)

# Plot predictions against actual observations
plt.figure(figsize=(10, 6))
plt.scatter(x_time, y_temp, alpha=0.1, label="Observed Data", color="blue")
plt.plot(all_x, all_y, color="red", linewidth=2, label="RBF Ridge Fit")
plt.xlabel("Time of Day (Minutes from Midnight)")
plt.ylabel("Temperature / Measured Value")
plt.title("RBF Prediction on Weather Station Data")
plt.legend()
plt.grid(True)
plt.show()

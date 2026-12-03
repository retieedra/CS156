# Here's a sample way to use this function

#gain(x, y, preds_y0, threshold=5)

best_gain = 0
best_threshold = 0

for threshold in np.unique(x):
    current_gain = gain(x, y, preds_y0, threshold)

    if current_gain > best_gain:
        best_gain = current_gain
        best_threshold = threshold

print("best threshold:", best_threshold)
print("gain:", best_gain)

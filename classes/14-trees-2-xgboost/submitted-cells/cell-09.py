right = x > best_threshold

best_right_gain = 0
best_right_threshold = 0

for threshold in np.unique(x[right]):
    score = gain(x[right], y[right], preds_y0[right], threshold)

    if score > best_right_gain:
        best_right_gain = score
        best_right_threshold = threshold

print("right threshold:", best_right_threshold)
print("gain:", best_right_gain)

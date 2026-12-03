left = x <= best_threshold

best_left_gain = 0
best_left_threshold = 0

for threshold in np.unique(x[left]):
    score = gain(x[left], y[left], preds_y0[left], threshold)

    if score > best_left_gain:
        best_left_gain = score
        best_left_threshold = threshold

print("left threshold:", best_left_threshold)
print("gain:", best_left_gain)

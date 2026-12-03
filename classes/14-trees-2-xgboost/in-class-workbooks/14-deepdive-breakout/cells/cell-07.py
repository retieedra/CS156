MAX_DEPTH = 2
NUM_ESTIMATORS = 2

tree_clf = xgb.XGBRegressor(objective="reg:squarederror", max_depth=MAX_DEPTH, n_estimators=NUM_ESTIMATORS)
tree_clf = tree_clf.fit(x_data, y_data)
plot_decision_surface(tree_clf)

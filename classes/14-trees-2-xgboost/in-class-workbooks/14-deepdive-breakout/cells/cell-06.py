tree_clf = tree.DecisionTreeRegressor(splitter='best', max_depth=2)
tree_clf = tree_clf.fit(x_data, y_data)
print(tree.export_text(tree_clf))

plot_decision_surface(tree_clf)

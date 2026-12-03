# This prints the second tree
fig, ax = plt.subplots(figsize=(10, 7))
xgb.plot_tree(tree_clf.get_booster(), num_trees=1, ax=ax)
plt.show()

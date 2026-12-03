def plot_decision_surface(tree_clf):
    xs = np.linspace(0, 4, 100)
    ys = np.linspace(0, 4, 100)
    x_mesh, y_mesh = np.meshgrid(xs, ys)

    vis_x = np.stack((x_mesh, y_mesh), axis=2).reshape(-1, 2)
    vis_y = tree_clf.predict(vis_x).reshape(100, 100)

    fig, ax = plt.subplots(figsize=(7, 7))
    contour = ax.contourf(x_mesh, y_mesh, vis_y, levels=np.linspace(-1, 1, 30), cmap="Blues")
    cbar = fig.colorbar(contour, ticks=np.linspace(-1, 1, 21), ax=ax)
    contour.set_clim(-1, 1)
    ax.scatter(x_data[:, 0], x_data[:, 1], c=y_data, edgecolors= "grey", cmap="Blues", vmin=-1, vmax=1)
    ax.set_xlabel("Feature 0")
    ax.set_ylabel("Feature 1")
    

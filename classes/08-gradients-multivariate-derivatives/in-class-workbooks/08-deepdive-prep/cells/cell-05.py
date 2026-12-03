def plot_decision_surface(params):
    xs = np.linspace(-2, 2, 100)
    ys = np.linspace(-2, 2, 100)
    x_mesh, y_mesh = np.meshgrid(xs, ys)

    vis_x = np.stack((x_mesh, y_mesh), axis=2).reshape(-1, 2)
    vis_y = predict_fn(params, vis_x).reshape(100, 100)

    fig, ax = plt.subplots(figsize=(7, 7))
    contour = ax.contourf(x_mesh, y_mesh, vis_y, levels=np.linspace(0, 1, 33), cmap="Blues")
    cbar = fig.colorbar(contour, ticks=np.linspace(0, 1, 11), ax=ax)
    contour.set_clim(0, 1)
    ax.scatter(x_data[:, 0], x_data[:, 1], c=y_data, edgecolors= "grey", cmap="Blues", vmin=0, vmax=1)

    preds = predict_fn(params, x_data)
    accuracy = metrics.accuracy_score(y_data, preds > 0.5)
    ax.set_title(f"Training set accuracy: {accuracy}") 

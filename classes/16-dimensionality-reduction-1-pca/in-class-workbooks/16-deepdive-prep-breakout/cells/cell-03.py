plt.plot(variances)
plt.vlines(np.searchsorted(variances, 0.8), 0, 1, colors='black')
plt.xlabel("Number of principal components")
plt.ylabel("Explained variance")

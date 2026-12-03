from sklearn import decomposition

pca = decomposition.PCA(n_components=2)
x_reduced_pca = pca.fit_transform(x_data)

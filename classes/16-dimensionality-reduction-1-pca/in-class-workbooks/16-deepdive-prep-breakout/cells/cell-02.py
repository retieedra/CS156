# Load in the data
data = datasets.load_digits()['data']

# Normalize to mean 0, variance 1
scaler = preprocessing.StandardScaler()
data_scaled = scaler.fit_transform(data)

# Fit PCA
pca = decomposition.PCA()
data_tfm = pca.fit_transform(data_scaled)

# Get the eigenvectors, and the amount of variance they explain
eig_vecs = pca.components_
variances = np.cumsum(pca.explained_variance_ratio_)

def vectorize_naive(x):
    vec = np.zeros((3,))
    if 'pizza' in x:
        vec[0] = 1
    if 'pineapple' in x:
        vec[1] = 1

    return vec

data_vec = np.vstack([vectorize_naive(x) for x in data])

print(data_vec)

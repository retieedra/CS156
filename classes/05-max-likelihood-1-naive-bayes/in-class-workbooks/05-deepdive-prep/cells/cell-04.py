def vectorize_smart(x):
    vec = np.zeros((3,))
    if x == 'pizza':
        vec[0] = 1
    elif x == 'pineapple':
        vec[1] = 1
    else:
        vec[2] = 1

    return vec

data_vec = np.vstack([vectorize_smart(x) for x in data])
print(data_vec)

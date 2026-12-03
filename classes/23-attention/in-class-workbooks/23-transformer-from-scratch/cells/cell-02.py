#share your version here.

def attention(Q, K, V):
    # score how strongly each query matches each key
    # scale the scores so softmax does not become too concentrated
    scores = dot(Q, K.T) / (K.shape[1] ** 0.5)

    # take a softmax of them
    weights = softmax(scores, axis=1)

    # dot products, how aligned key with query 
    return dot(weights, V)

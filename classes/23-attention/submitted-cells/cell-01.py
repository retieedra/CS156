from numpy import array
from numpy import random
from numpy import dot
from scipy.special import softmax

def attention(Q, K, V):
    # score how strongly each query matches each key
    # scale the scores so softmax does not become too concentrated
    scores = dot(Q, K.T) / (K.shape[1] ** 0.5)

    # take a softmax of them
    weights = softmax(scores, axis=1)

    # dot products, how aligned key with query 
    return dot(weights, V)

# each query matches its own key better, giving weights of about 0.67 and 0.33
# so the first output should be 0.67*[10, 0] + 0.33*[0, 10] = [6.7, 3.3]
# the second query has the opposite match, so its output should be [3.3, 6.7]
Q = array([[1., 0.], [0., 1.]])
K = array([[1., 0.], [0., 1.]])
V = array([[10., 0.], [0., 10.]])

print(attention(Q, K, V))

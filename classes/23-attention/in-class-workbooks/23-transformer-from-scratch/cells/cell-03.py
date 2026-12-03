#Ana

from numpy import array
from numpy import random
from numpy import dot
from scipy.special import softmax

#put your implementation here
from numpy import sqrt, triu, ones, inf, where, concatenate

def attention(Q, K, V, mask=None):
    """Scaled dot-product attention (Eq. 1): softmax(QK^T / sqrt(d_k)) V"""
    d_k = K.shape[-1]
    scores = dot(Q, K.T) / sqrt(d_k)              # compatibility of each query with each key
    if mask is not None:
        scores = where(mask, -inf, scores)        # block illegal connections (decoder)
    weights = softmax(scores, axis=-1)            # each row sums to 1
    return dot(weights, V), weights

# Toy input: 4 "words", each a 3-dim embedding (rows of X)
X = array([[1, 0, 0],
           [0, 1, 0],
           [1, 1, 0],
           [0, 0, 1]], dtype=float)

# Learned projections W_Q, W_K, W_V (random here); self-attention: Q, K, V all come from X
random.seed(42)
d_model, d_k = 3, 3
W_Q, W_K, W_V = (random.randint(3, size=(d_model, d_k)) for _ in range(3))
Q, K, V = dot(X, W_Q), dot(X, W_K), dot(X, W_V)

out, w = attention(Q, K, V)
print("Attention weights (rows sum to 1):\n", w.round(3))
print("Output:\n", out.round(3))

# Masked (decoder) self-attention: position i can only attend to positions <= i
causal = triu(ones((4, 4)), k=1).astype(bool)
_, w_masked = attention(Q, K, V, mask=causal)
print("Masked weights (upper triangle = 0):\n", w_masked.round(3))

# Multi-head attention (Sec. 3.2.2): h heads, each with its own projections, then concat and project with W_O
def multi_head(X, h=2, d_k=2):
    heads = []
    for _ in range(h):
        Wq, Wk, Wv = (random.randn(X.shape[1], d_k) for _ in range(3))
        heads.append(attention(dot(X, Wq), dot(X, Wk), dot(X, Wv))[0])
    W_O = random.randn(h * d_k, X.shape[1])
    return dot(concatenate(heads, axis=-1), W_O)

print("Multi-head output shape:", multi_head(X).shape)

random.seed(42)

# example input vectors for three tokens
X = array([[1., 0., 1., 0.],
           [0., 1., 0., 1.],
           [1., 1., 0., 0.]])

def normalize(x):
    # normalize the features within each token
    return (x - x.mean(axis=1, keepdims=True)) / (
        x.var(axis=1, keepdims=True) + 1e-6
    ) ** 0.5

# use two heads, each with its own query, key and value projections
heads = []
for i in range(2):
    WQ = random.randn(4, 2) / 2
    WK = random.randn(4, 2) / 2
    WV = random.randn(4, 2) / 2

    heads.append(attention(dot(X, WQ), dot(X, WK), dot(X, WV)))

# join the heads and combine their information
joined = array(heads).transpose(1, 0, 2).reshape(3, 4)
WO = random.randn(4, 4) / 2

# add the original input back, then normalize
x = normalize(X + dot(joined, WO))

# feed-forward network: expand, apply relu, then return to four features
W1 = random.randn(4, 8) / 2
W2 = random.randn(8, 4) / (8 ** 0.5)

hidden = dot(x, W1).clip(min=0)
f = dot(hidden, W2)

# add the input back and normalize again
output = normalize(x + f)

print(output.round(3))
print(output.shape)

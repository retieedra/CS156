import numpy as np

class RNN:
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.W1 = np.random.uniform(size=(input_dim, hidden_dim))
        self.W2 = np.random.uniform(size=(hidden_dim, hidden_dim))
        self.W3 = np.random.uniform(size=(hidden_dim, output_dim))

        self.b1 = np.random.uniform(size=(hidden_dim,))
        self.b2 = np.random.uniform(size=(output_dim,))

    def step(self, X, H):
        H = np.tanh(X @ self.W1 + H @ self.W2 + self.b1)
        Y = H @ self.W3 + self.b2
        return H, Y

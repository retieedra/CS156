import numpy as np

# Observations (1 = Late, 0 = On Time)
obs = np.array([1,1,0,0,1,0,1])

# Initializations
x0 = np.array([0.9, 0.1])                  # state 0 = studied, state 1 = partied
A = np.array([[0.9, 0.1],[0.9, 0.1]])      # prof's prior: parties 1 night in 10
B = np.array([[0.5, 0.5],[0.5, 0.5]])      # studied -> on time, partied -> late

# Forward pass to calculate the alphas
def calc_alpha(x0, A, B, y):
    n = len(x0)
    N = len(y)
    alpha = np.zeros((n, N))
    alpha[:, 0] = x0 * B[:, y[0]]
    for t in range(1, N):
        alpha[:, t] = (alpha[:, t-1] @ A) * B[:, y[t]]
    return alpha

# Backward pass to calculate the betas
def calc_beta(x0, A, B, y):
    n = len(x0)
    N = len(y)
    beta = np.zeros((n, N))
    beta[:, N-1] = 1.0
    for t in range(N-2, -1, -1):
        beta[:, t] = A @ (B[:, y[t+1]] * beta[:, t+1])
    return beta

# E step
def e_step(x0, A, B, y):
    n = len(x0)
    N = len(y)
    alpha = calc_alpha(x0, A, B, y)
    beta = calc_beta(x0, A, B, y)
    # Marginal probability of all observations
    p_y = sum(alpha[:,-1])
    gamma = (alpha * beta) / p_y
    xi = alpha[:,np.newaxis,0:-1] * A[:,:,np.newaxis] * B[np.newaxis,0:,y[1:]] * beta[np.newaxis,0:,1:] / p_y
    return gamma, xi

# M step
def m_step(gamma, xi, y):
    symbols = np.unique(y)
    A_new = np.sum(xi, axis = 2)/np.sum(xi, axis = (1,2))[:,np.newaxis]
    B_new = np.zeros(B.shape)
    for k in range(0,len(symbols)):
        B_new[:,k] = np.sum(gamma[:,y == symbols[k]], axis = 1) / np.sum(gamma, axis = 1)
    return A_new, B_new

# Run the EM algorithm
for steps in range(0,15):
    [gamma, xi] = e_step(x0, A, B, obs)
    [A,B] = m_step(gamma, xi, obs)

print(A)
print(B)

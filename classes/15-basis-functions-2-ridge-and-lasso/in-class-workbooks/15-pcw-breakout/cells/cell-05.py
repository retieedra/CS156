import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.linear_model import Ridge

# Load dataset directly from URL
url = "https://gist.github.com/Prof-Watson/39f9ba7a309499a4155763a66a346847/raw"

# Load columns: 1 (Date), 2 (Time in HHMM), 4 (Air Temp)
df = pd.read_csv(url, sep=r"\s+", header=None)
data = df.iloc[:, [1, 2, 4]].values

# Map HHMM to total minutes past midnight (0 to 1439)
data[:, 1] = (data[:, 1] // 100) * 60 + (data[:, 1] % 100)

# Filter out missing/invalid temperature values (-9999 or similar)
valid = data[:, 2] > -1000
clean_data = data[valid]

# Feature X: Time in minutes (reshape to 2D array)
x_time = clean_data[:, 1].reshape(-1, 1)

# Target y: Temperature (reshape to 2D array)
y_temp = clean_data[:, 2].reshape(-1, 1)

# Define centers spanning the 24-hour day (in minutes: 0 to 1440)
centers = np.linspace(0, 1440, 25).reshape(-1, 1)

# RBF Hyperparameters setup
sigma = 10000.0   
alpha = 0.01

find_params = 100
high_score = [sigma, alpha, -np.inf]

for i in range(find_params):
    # Transform time feature into RBF feature representation
    X_rbf = rbf_kernel(x_time, centers, gamma=1.0 / sigma)
    
    # Fit Ridge regression model on the RBF features
    regr = Ridge(alpha=alpha, fit_intercept=True)
    regr.fit(X_rbf, y_temp)
    score = regr.score(X_rbf, y_temp)
    
    #grid search parameters
    if score > high_score[2]:
        high_score = [sigma, alpha, score]
        alpha = random.random() * alpha + random.randint(0, 10) * .01
        sigma += random.randint(-1000, 1000)
    else:
        alpha = high_score[1] * random.random() + random.randint(0, 10) * .01
        sigma = high_score[0] + random.randint(-1000, 1000)

print("Best Parameters [Sigma, Alpha, Score]:", high_score)

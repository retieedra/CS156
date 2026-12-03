import pandas as pd
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics.pairwise import rbf_kernel

# Load dataset
url = "https://gist.github.com/Prof-Watson/39f9ba7a309499a4155763a66a346847/raw"
df = pd.read_csv(url, sep=r"\s+", header=None)

# Select columns using integer indices instead of string names
# (column 1: date, column 2: time in HHMM, column 4: temperature)
data = df.iloc[:, [1, 2, 4]].values

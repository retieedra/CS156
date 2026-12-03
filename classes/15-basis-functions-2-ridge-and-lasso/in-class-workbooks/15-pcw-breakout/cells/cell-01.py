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
data = df.iloc[:, [1, 2, 4, 8]].copy()

#df.head()

# 1. Prepare Data
valid = data[:, 2] > -1000
dates_raw = data[valid, 0]           # YYYYMMDD
minutes = data[valid, 1]             # HHMM format from file

# Convert HHMM to total minutes past midnight (0-1439)
minutes = (minutes // 100) * 60 + (minutes % 100)
y = data[valid, 2]                   # Temperature (°C)

dates_dt = pd.to_datetime(dates_raw.astype(int).astype(str), format='%Y%m%d')
day_of_year = dates_dt.dayofyear.values
year_continuous = dates_dt.year.values + (day_of_year / 365.25)

# 2. High-Resolution Periodic & Temporal Encodings
min_ang = 2 * np.pi * minutes / 1440.0
day_ang = 2 * np.pi * day_of_year / 365.25

# 3. Dense Grid Search Hyperparameters
grid_minutes = np.linspace(0, 1440, 24, endpoint=False)   # 24 hourly centers
grid_days = np.linspace(1, 365.25, 24, endpoint=False)     # 24 seasonal centers

X_coords = np.column_stack([
    np.cos(min_ang), np.sin(min_ang),
    np.cos(day_ang), np.sin(day_ang)
])

center_list = []
for d in grid_days:
    for m in grid_minutes:
        m_a = 2 * np.pi * m / 1440.0
        d_a = 2 * np.pi * d / 365.25
        center_list.append([np.cos(m_a), np.sin(m_a), np.cos(d_a), np.sin(d_a)])

centers_coords = np.array(center_list)

# 4. Fit Model with Scaled Hyperparameters
gamma = 2.0   # Narrower RBF width to capture rapid diurnal changes
X_rbf = rbf_kernel(X_coords, centers_coords, gamma=gamma)

alphas = np.logspace(-4, 2, 10)
model = RidgeCV(alphas=alphas, fit_intercept=True).fit(X_rbf, y)

# 5. Evaluate Performance
y_pred = model.predict(X_rbf)
r2 = r2_score(y, y_pred)
mae = mean_absolute_error(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))

print(f"R² Score: {r2:.4f}")
print(f"MAE: {mae:.3f}°C")
print(f"RMSE: {rmse:.3f}°C")
print(f"Best Alpha: {model.alpha_}")

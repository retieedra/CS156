# alexia 's code 
import numpy as np
import matplotlib.pyplot as plt
from sklearn import linear_model

years = range(2011, 2017)
url = 'https://www.ncei.noaa.gov/pub/data/uscrn/products/subhourly01/%d/CRNS0101-05-%d-CA_Yosemite_Village_12_W.txt'
files = [url % (y, y) for y in years]
usecols = [3, 4, 8]   # LST_DATE, LST_TIME (local time, not UTC), AIR_TEMPERATURE

data = np.vstack([np.loadtxt(f, usecols=usecols) for f in files])   # numpy can read URLs directly
data = data[data[:, 2] > -1000]          # remove missing values (-9999)

date = data[:, 0]
hour = np.floor_divide(data[:, 1], 100) + np.mod(data[:, 1], 100) / 60   # 0 - 24
temp = data[:, 2]
year = np.floor_divide(date, 10000)
month = np.mod(np.floor_divide(date, 100), 100)
day = np.mod(date, 100)
day_of_year = (month - 1) * 30.5 + day   # approx day of year, 1 - 366

regr = linear_model.LinearRegression()
regr.fit(hour.reshape(-1, 1), temp)
print("Linear model R^2:", regr.score(hour.reshape(-1, 1), temp))

plt.scatter(hour[::50], temp[::50], s=1, label='Data (every 50th point)')
plt.plot([0, 24], regr.predict([[0], [24]]), color='r', label='Linear prediction')
plt.xlabel("Hour of day"); plt.ylabel("Temperature (C)"); plt.legend()
plt.show()

from sklearn.metrics.pairwise import rbf_kernel
from sklearn.linear_model import Ridge

# Load data (same as cell 1)
url = 'https://www.ncei.noaa.gov/pub/data/uscrn/products/subhourly01/%d/CRNS0101-05-%d-CA_Yosemite_Village_12_W.txt'
data = np.vstack([np.loadtxt(url % (y, y), usecols=[3, 4, 8]) for y in range(2011, 2017)])
data = data[data[:, 2] > -1000]
date, time, temp = data[:, 0], data[:, 1], data[:, 2]
hour = time // 100 + (time % 100) / 60
year = date // 10000
day_of_year = ((date // 100) % 100 - 1) * 30.5 + date % 100

# Inputs: hour of day and day of year, scaled to 0-1
X = np.column_stack([hour / 24, day_of_year / 366])

# 8 x 12 grid of RBF centers
grid_h, grid_d = np.meshgrid(np.linspace(0, 1, 8), np.linspace(0, 1, 12))
centers = np.column_stack([grid_h.ravel(), grid_d.ravel()])

sigma = 0.01
alpha = 0.001
X_rbf = rbf_kernel(X, centers, gamma=1.0 / sigma)

# Train on 2011-2015, test on 2016
train = year < 2016
test = year == 2016
rbf_model = Ridge(alpha=alpha).fit(X_rbf[train], temp[train])
pred = rbf_model.predict(X_rbf[test])

plt.figure(figsize=(10, 4))
plt.plot(temp[test], lw=0.3, label='2016 actual')
plt.plot(pred, color='r', lw=0.5, label='RBF prediction')
plt.ylabel("Temperature (C)"); plt.legend()
plt.show()

from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

url = 'https://www.ncei.noaa.gov/pub/data/uscrn/products/subhourly01/%d/CRNS0101-05-%d-CA_Yosemite_Village_12_W.txt'
data = np.vstack([np.loadtxt(url % (y, y), usecols=[3, 4, 8]) for y in range(2011, 2017)])
data = data[data[:, 2] > -1000]
date, time, temp = data[:, 0], data[:, 1], data[:, 2]
hour = time // 100 + (time % 100) / 60
year = date // 10000
day_of_year = ((date // 100) % 100 - 1) * 30.5 + date % 100
train, test = year < 2016, year == 2016

# Linear model
lin = LinearRegression().fit(hour[train].reshape(-1, 1), temp[train])
lin_pred = lin.predict(hour[test].reshape(-1, 1))

# RBF model
X = np.column_stack([hour / 24, day_of_year / 366])
grid_h, grid_d = np.meshgrid(np.linspace(0, 1, 8), np.linspace(0, 1, 12))
centers = np.column_stack([grid_h.ravel(), grid_d.ravel()])
X_rbf = rbf_kernel(X, centers, gamma=1.0 / 0.01)
rbf_pred = Ridge(alpha=0.001).fit(X_rbf[train], temp[train]).predict(X_rbf[test])

# Metrics: RMSE (average error in C) and R^2, on 2016
print("Linear -> RMSE: %.2f C, R^2: %.3f" % (np.sqrt(mean_squared_error(temp[test], lin_pred)), r2_score(temp[test], lin_pred)))
print("RBF    -> RMSE: %.2f C, R^2: %.3f" % (np.sqrt(mean_squared_error(temp[test], rbf_pred)), r2_score(temp[test], rbf_pred)))

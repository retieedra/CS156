
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Inputs: minute of day (0-1435) and day of year, target: air temperature
minute = data[valid, 1]
dates  = pd.to_datetime(data[valid, 0].astype(int).astype(str), format='%Y%m%d')
doy    = dates.dayofyear.values + minute / 1440
year   = dates.year.values
temps  = data[valid, 2]

def on_circle(x, period):
    # Place each value on a unit circle so the ends of the cycle meet:
    # minute 1435 lands next to minute 0, Dec 31 next to Jan 1.
    angle = 2 * np.pi * x / period
    return np.column_stack([np.cos(angle), np.sin(angle)])

# Evenly spaced centres around each cycle (like the 6 height centres in the example)
n_day, n_year = 12, 8
day_centers  = on_circle(np.arange(n_day)  * 1440   / n_day,  1440)
year_centers = on_circle(np.arange(n_year) * 365.25 / n_year, 365.25)

# Try playing with these, as in the original cell
sigma = 3.0
alpha = 1.0

def expand(minute, doy):
    D = rbf_kernel(on_circle(minute, 1440),  day_centers,  gamma=1.0 / sigma)
    S = rbf_kernel(on_circle(doy,    365.25), year_centers, gamma=1.0 / sigma)
    DS = (D[:, :, None] * S[:, None, :]).reshape(len(minute), -1)  # daily shape changes with season
    return D, np.hstack([D, S, DS])

D, X = expand(minute, doy)
print("x.shape", X.shape)

# Train on 2011-2015, test on 2016
test  = year == year.max()
train = ~test

# Model A: time of day only (direct analogue of the height example)
regr_day = Ridge(alpha=alpha).fit(D[train], temps[train])
# Model B: time of day + season + interaction
regr = Ridge(alpha=alpha).fit(X[train], temps[train])

for name, m, F in [("RBF time of day", regr_day, D), ("RBF day x season", regr, X)]:
    rmse = np.sqrt(mean_squared_error(temps[test], m.predict(F[test])))
    print(f"{name:18s} train R2 = {m.score(F[train], temps[train]):.3f}   "
          f"test R2 = {m.score(F[test], temps[test]):.3f}   test RMSE = {rmse:.2f} C")

# Plot predicted daily curve for a winter day and a summer day
all_min = np.linspace(0, 1435, 288)
plt.figure()
plt.scatter(minute[::50], temps[::50], s=1, alpha=0.1, color='b', label='Data')
plt.plot(all_min, regr_day.predict(expand(all_min, np.full(288, 180.0))[0]), 'k', label='Time of day only')
for day, col, lab in [(15, 'c', 'Model, mid-Jan'), (196, 'r', 'Model, mid-Jul')]:
    plt.plot(all_min, regr.predict(expand(all_min, np.full(288, float(day)))[1]), col, label=lab)
plt.xlabel("Minute of day (UTC)")
plt.ylabel("Air temperature (°C)")
plt.legend()
plt.show()

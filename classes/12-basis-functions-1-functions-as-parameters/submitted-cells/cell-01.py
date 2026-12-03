import numpy as np
import matplotlib.pyplot as plt
from sklearn import linear_model
from urllib.request import urlopen

years = range(2011, 2017)
usecols = [1, 2, 8]

# my code cell could not find the data so i had to load it to girhub and import it in
base_url = (
    "https://raw.githubusercontent.com/retieedra/CS156/main/"
    "classes/12-basis-functions-1-functions-as-parameters/"
    "data/yosemite-temperatures"
)

data = []
for year in range(2011, 2017):
    url = f"{base_url}/CRNS0101-05-{year}-CA_Yosemite_Village_12_W.txt"
    with urlopen(url) as file:
        data.append(np.loadtxt(file, usecols=[1, 2, 8]))

data = np.vstack(data)

# Map from HHmm to an integer
data[:, 1] = np.floor_divide(data[:, 1], 100) * 60 + np.mod(data[:, 1], 100)
valid = data[:, 2] > -1000

x_train = data[valid, 1].reshape(-1, 1)
y_train = data[valid, 2]
regr = linear_model.LinearRegression()
regr.fit(x_train, y_train)

x_predict = [[0], [1435]]
y_predict = regr.predict(x_predict)

plt.scatter(data[valid, 1], data[valid, 2], label='Data', color='b')
plt.plot(x_predict, y_predict, label='Linear prediction', color='r')
plt.legend(loc='best')
plt.show()

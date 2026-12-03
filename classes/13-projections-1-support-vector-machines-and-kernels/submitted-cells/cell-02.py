import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

data_link = (
    "https://gist.github.com/Prof-Watson/"
    "dedfbf237d013900fa5c4b54c5fd939a/raw/"
    "537b2085eca3dc0c62ce526f30977005456e9026/yosemite_data.txt"
)

data = pd.read_csv(data_link, sep=r"\s+", header=None)

# remove missing temperature readings
data = data[data[8] != -9999.0].copy()

# use temperature to predict month
X = data[[8]]
y = pd.to_datetime(data[1].astype(str), format="%Y%m%d").dt.month

# split the data
SEED = 42
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED
)

# linear kernel
svc = SVC(kernel="linear")
svc.fit(X_train, y_train)
y_pred = svc.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
print("Linear kernel")
print(cm)
print(classification_report(y_test, y_pred, digits=4))

# quadratic kernel
svc = SVC(kernel="poly", degree=2)
svc.fit(X_train, y_train)
y_pred = svc.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
print("Quadratic kernel")
print(cm)
print(classification_report(y_test, y_pred, digits=4))

# radial basis kernel
svc = SVC(kernel="rbf")
svc.fit(X_train, y_train)
y_pred = svc.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
print("Radial basis kernel")
print(cm)
print(classification_report(y_test, y_pred, digits=4))

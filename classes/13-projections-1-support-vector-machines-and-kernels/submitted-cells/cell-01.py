import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

data_link = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00267/data_banknote_authentication.txt"
)
col_names = ["variance", "skewness", "curtosis", "entropy", "class"]
bankdata = pd.read_csv(
    data_link, names=col_names, sep=",", header=None
)

y = bankdata["class"]
X = bankdata.drop("class", axis=1)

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

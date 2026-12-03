import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

url = "https://www.kaggle.com/api/v1/datasets/download/murderaccountability/homicide-reports"
df = pd.read_csv(
    url,
    compression="zip",
    usecols=["Weapon", "Crime Solved"],
    dtype="category"
)

# remove cases where the weapon or solved status is unknown
df = df.dropna(subset=["Weapon"])
df = df[(df["Weapon"] != "Unknown") & df["Crime Solved"].isin(["Yes", "No"])].copy()

guns = ["Firearm", "Handgun", "Rifle", "Shotgun", "Gun"]
df["firearm"] = df["Weapon"].isin(guns).astype(int)
df["solved"] = df["Crime Solved"].map({"Yes": 1, "No": 0})

X = df[["firearm"]]
y = df["solved"]

model = LogisticRegression()
model.fit(X, y)

# predict for a case without a firearm and one with a firearm
cases = pd.DataFrame({"firearm": [0, 1]})
probs = model.predict_proba(cases)[:, 1]

print("No firearm:", round(probs[0] * 100, 1), "% solved")
print("Firearm:", round(probs[1] * 100, 1), "% solved")

plt.bar(["No firearm", "Firearm"], probs * 100)
plt.ylabel("Predicted probability of being solved (%)")
plt.ylim(0, 100)
plt.show()

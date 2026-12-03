#titanic linear regression
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
from io import StringIO
from sklearn.linear_model import LinearRegression

# Load Titanic dataset
file_id = "1Uzux8-5IzQOr-l7-zCONShsAvzP4JgTA"
url = f"https://drive.google.com/uc?export=download&id={file_id}"

#url = "https://raw.githubusercontent.com/dsindy/kaggle-titanic/master/data/train.csv"


response = requests.get(url)
response.raise_for_status()

titanic_df = pd.read_csv(StringIO(response.text))

# Keep variables used in the regression and remove missing values
df = titanic_df[["Pclass", "Age", "SibSp", "Fare"]].dropna()

# Independent variables and dependent variable
X = df[["Pclass", "Age", "SibSp"]]
y = df["Fare"]

# Fit the same model as before (with intercept)
model = LinearRegression()
model.fit(X, y)

# We cannot display all 3 predictors + Fare in 3D,
# so hold SibSp constant at 0 and visualize that slice
sibsp_fixed = 0

# Create grid for Pclass and Age
p_grid = np.linspace(1, 3, 30)
a_grid = np.linspace(df["Age"].min(), df["Age"].max(), 30)

P, A = np.meshgrid(p_grid, a_grid)

# Create predictor combinations for the grid
grid = pd.DataFrame({
    "Pclass": P.ravel(),
    "Age": A.ravel(),
    "SibSp": sibsp_fixed
})

# Predict Fare for each point on the grid
Z = model.predict(grid).reshape(P.shape)

# Use actual passengers with SibSp = 0 for comparison
plot_df = df[df["SibSp"] == sibsp_fixed]

# Create 3D plot
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection="3d")

# Regression plane
ax.plot_surface(P, A, Z, alpha=0.5)

# Actual Titanic observations
ax.scatter(
    plot_df["Pclass"],
    plot_df["Age"],
    plot_df["Fare"],
    s=25
)

# Labels
ax.set_xlabel("Passenger Class")
ax.set_ylabel("Age")
ax.set_zlabel("Fare")
ax.set_title("Titanic Fare Regression\n(SibSp fixed at 0)")

plt.tight_layout()
plt.show()

import pandas as pd
import matplotlib.pyplot as plt

url = "https://www.kaggle.com/api/v1/datasets/download/murderaccountability/homicide-reports"
df = pd.read_csv(url, compression="zip",
                 usecols=["State", "Agency Type", "Agency Name"],
                 dtype="category")

df = df[(df["State"] == "Illinois") &
        (df["Agency Type"] == "Municipal Police")]

df["Agency Name"].value_counts().head(10).plot(kind="bar")
plt.ylabel("Number of homicide records")
plt.title("Illinois: top 10 municipal police agencies")
plt.show()

# SCRIPT 1 CODE (IRIS DATASET)
# Import the libraries we need (pandas is used to work with tabular data, matplotlib is used to create the scatter plot, and load_iris gives us the classic Iris dataset from scikit-learn.
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# STEP 1: Loading the Iris dataset into a pandas DataFrame.
#CONTEXT
# The Iris dataset contains measurements from 150 iris flower (a type of flowering plant).
# The dataset contains three iris species: 1)Setosa 2)Versicolor 3)Virginica
# For each flower, four measurements were recorded: 1)sepal length 2)sepal width 3)petal length 4)petal width
# Sepals are the leaf-like structures underneath the flower petals and petals are the colored parts of the flower.
# All measurements are recorded in centimeters (cm).
iris = load_iris(as_frame=True)

# iris.frame is already a pandas DataFrame containing the flower
# measurements and a numerical target column.
df = iris.frame.copy()

# The target column stores the species as numbers: 0 = Setosa, 1 = Versicolor, 2 = Virginica
# We are creating a new "species" column containing the actual species names so that the plot is easier to interpret.

df["species"] = df["target"].map( {0: iris.target_names[0],1: iris.target_names[1], 2: iris.target_names[2],})

# STEP 2: Droping all rows where sepal length is greater than 5 cm.
# Each row represents one flower so this filtering step removes flowers whose sepals are longer than 5 cm.
# Therefore, the remaining dataset contains only flowers with sepal length less than or equal to 5 cm.

df_filtered = df[df["sepal length (cm)"] <= 5].copy()

# STEP 3: Creating a scatter plot of petal length vs. sepal length.
# Each dot in the graph represents one individual iris flower.
# x-axis:sepal length in centimeters
# y-axis: petal length in centimeters
# Each species is plotted separately so that it receives a different color.

plt.figure(figsize=(8, 6))

for species in df_filtered["species"].unique():
    # Selecting only the flowers belonging to the current species.
    species_data = df_filtered[df_filtered["species"] == species]
    # Ploting those flowers.
    plt.scatter(
        species_data["sepal length (cm)"],species_data["petal length (cm)"],
        label=species)

# STEP 4: Adding labels and a legend so the graph can be understood without needing to look at the code.

plt.title("Iris Flowers with Sepal Length ≤ 5 cm")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")

# The legend shows which color corresponds to which iris species.
plt.legend(title="Iris Species", loc="upper left")

# This prevents labels from being cut off around the edges of the figure.
plt.tight_layout()

# Display the completed scatter plot.
plt.show()

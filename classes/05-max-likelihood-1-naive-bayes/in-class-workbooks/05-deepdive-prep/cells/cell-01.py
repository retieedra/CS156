import numpy as np
from sklearn.naive_bayes import MultinomialNB

like = ['pizza'] * 5 + ['pineapple'] * 5
dislike = ['pineapple pizza'] * 5

data = like + dislike
labels = [1] * 5 + [1] * 5 + [0] * 5

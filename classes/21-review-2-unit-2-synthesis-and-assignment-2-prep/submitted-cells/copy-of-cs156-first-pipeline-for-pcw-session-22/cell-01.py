import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import numpy as np
import seaborn as sns

# installs Sentence Transformers which gives us a pretrained MiniLM encoder
%pip install sentence-transformers
from sentence_transformers import SentenceTransformer
from sklearn import model_selection, linear_model, metrics

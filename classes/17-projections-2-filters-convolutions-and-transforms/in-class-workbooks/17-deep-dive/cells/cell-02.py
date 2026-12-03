from scipy import misc
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

face = misc.face(gray=False)
face = np.array(Image.fromarray(face).resize((224, 224)))
face = face / 255.0 

plt.imshow(face)

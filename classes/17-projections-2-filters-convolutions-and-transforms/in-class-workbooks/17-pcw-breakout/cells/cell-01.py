# modified from the docs 
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.correlate2d.html
from scipy import signal
from scipy import misc
import numpy as np
import matplotlib.pyplot as plt

face = misc.face(gray=True) - misc.face(gray=True).mean()
plt.imshow(face, cmap="Greys")
plt.colorbar()

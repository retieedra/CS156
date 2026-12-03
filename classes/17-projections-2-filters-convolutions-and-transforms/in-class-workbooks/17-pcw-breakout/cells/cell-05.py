corr = signal.correlate2d(face, template, boundary='symm', mode='same')
plt.imshow(corr, cmap="Greys")
plt.colorbar()

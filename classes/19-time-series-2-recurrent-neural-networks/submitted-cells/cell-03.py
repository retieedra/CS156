X = np.random.uniform(size=(BATCH_SIZE, INPUT_DIM))
H = np.zeros(shape=(BATCH_SIZE, HIDDEN_DIM))

H, Y = rnn.step(X, H)

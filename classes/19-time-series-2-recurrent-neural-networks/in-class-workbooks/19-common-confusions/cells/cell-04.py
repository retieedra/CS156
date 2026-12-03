XS = [np.random.uniform(size=(BATCH_SIZE, INPUT_DIM)) for _ in range(3)]
H = np.zeros(shape=(BATCH_SIZE, HIDDEN_DIM))

H, Y0 = rnn.step(XS[0], H)
H, Y1 = rnn.step(XS[1], H)
H, Y2 = rnn.step(XS[2], H)

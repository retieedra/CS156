# models 2 and 3: ffn without and with dropout

ffn_predictions = []
dropout_predictions = []

ffn_histories = []
dropout_histories = []

for train, validation, test in splits:
    # start each fold with a fresh model
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)

    x_train = X[train]
    x_val = X[validation]
    x_test = X[test]

    # convert scores 2, 3 and 4 into labels 0, 1 and 2
    y_train = y[train] - 2
    y_val = y[validation] - 2

    ffn = create_ffn(0)
    # here we set the dropout rate
    ffn_dropout = create_ffn(0.2)

    # match the starting weights
    ffn_dropout.set_weights(ffn.get_weights())

    # train model 2 for exactly 20 epochs
    history = ffn.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=20,
        batch_size=32,
        shuffle=False,
        verbose=0)

    ffn_histories.append(history.history)

    # choose the largest output and convert back to the original scores
    outputs = ffn.predict(x_test, verbose=0)
    predictions = outputs.argmax(axis=1) + 2
    ffn_predictions.extend(predictions)

    # train model 3 with the same settings and batch order
    history = ffn_dropout.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=20,
        batch_size=32,
        shuffle=False,
        verbose=0)

    dropout_histories.append(history.history)

    outputs = ffn_dropout.predict(x_test, verbose=0)
    predictions = outputs.argmax(axis=1) + 2
    dropout_predictions.extend(predictions)

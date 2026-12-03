EOS, SOS = 3, 4
grades = y.astype("int32") - 2
decoder_inputs = np.column_stack([np.full(len(y), SOS), grades])
targets = np.column_stack([grades, np.full(len(y), EOS)])

def create_seq2seq():
    context = tf.keras.Input(shape=(384,))
    tokens = tf.keras.Input(shape=(None,), dtype="int32")

    hidden = tf.keras.layers.Dense(8, activation="tanh")(context)
    cell = tf.keras.layers.Dense(8, activation="tanh")(context)
    embedded = tf.keras.layers.Embedding(5, 8)(tokens)
    decoded = tf.keras.layers.LSTM(8, return_sequences=True)(
        embedded, initial_state=[hidden, cell]
    )
    outputs = tf.keras.layers.Dense(4)(decoded)

    model = tf.keras.Model([context, tokens], outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.001),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    )
    return model

seq_predictions = []
seq_actual = []

for train, validation, test in splits:
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    seq2seq = create_seq2seq()

    seq2seq.fit(
        [X[train], decoder_inputs[train]], targets[train],
        validation_data=(
            [X[validation], decoder_inputs[validation]],
            targets[validation]
        ),
        epochs=100,
        batch_size=32,
        shuffle=False,
        verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        )]
    )

    # generate without supplying the correct grade
    tokens = np.full((len(test), 1), SOS, dtype="int32")
    for _ in range(2):
        outputs = seq2seq.predict([X[test], tokens], verbose=0)
        next_token = outputs[:, -1].argmax(axis=1)
        tokens = np.column_stack([tokens, next_token])

    valid = (tokens[:, 1] < EOS) & (tokens[:, 2] == EOS)
    predictions = np.where(valid, tokens[:, 1] + 2, 0)
    seq_predictions.extend(predictions)
    seq_actual.extend(y[test])

print("accuracy:", metrics.accuracy_score(seq_actual, seq_predictions))
print("invalid outputs:", np.sum(np.asarray(seq_predictions) == 0))

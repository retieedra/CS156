# use the same network structure for both neural models, with param for dropout
def create_ffn(dropout):
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(384,)),
        tf.keras.layers.Dense(8, activation="sigmoid"),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(3)
    ])

    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
        # the three outputs are raw logits
        loss=tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=True
        )
    )

    return model

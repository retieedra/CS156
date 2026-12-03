model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# turn each text into 384 numbers without training minilm
X = model.encode(df["text"].tolist(), normalize_embeddings=True)

# keep the scores separate as the labels
y = df["score"].to_numpy()

# if all responses are successful prints (260, 384) which is the shape of the data
X.shape

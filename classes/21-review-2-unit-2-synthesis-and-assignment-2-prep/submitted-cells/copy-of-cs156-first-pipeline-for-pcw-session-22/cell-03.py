# count the responses for each score
score_counts = df["score"].value_counts()

# count the responses for each score and put them in order
score_counts = df["score"].value_counts().sort_index()

print(score_counts)

# put the course, question and response together for minilm
df["text"] = "course: " + df["course"] + "\nquestion: " + df["question"] + "\nresponse: " + df["response"]

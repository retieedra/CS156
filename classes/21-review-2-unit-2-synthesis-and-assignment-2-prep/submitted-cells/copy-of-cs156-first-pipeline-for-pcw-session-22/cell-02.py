url = "https://raw.githubusercontent.com/retieedra/CS156/main/assignments/01-first-pipeline/predicting-poll-scores/data/"

df = pd.read_csv(url + "graded_polls.csv")
df2 = pd.read_csv(url + "minerva_graded_polls_student_2.csv")

df2 = df2.rename(columns={
    "Poll record ID": "response_id",
    "Class": "course",
    "Poll question": "question",
    "Answer": "response",
    "Score": "score",
    "Session number": "session_number",
    "Grading tag": "grading_tag"
})

df = pd.concat([df, df2[df.columns]], ignore_index=True)
df.head()

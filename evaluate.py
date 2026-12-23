"""Measure retrieval quality: does the right chunk come back for each question?"""
from rag import build_index, chunk_text, retrieve

# (question, a phrase that the correct chunk must contain)
TESTS = [
    ("Which university degree is the candidate doing?", "B.Tech Computer Science"),
    ("What is the grade point average?", "CGPA 8.7"),
    ("Has the candidate studied probability?", "linear algebra, probability"),
    ("Which programming languages are known?", "Python, Go"),
    ("Any experience with relational or in-memory databases?", "PostgreSQL and Redis"),
    ("Can the candidate work with containers?", "Docker"),
    ("Has the candidate built data pipelines?", "Airflow"),
    ("Has the candidate made a job run faster?", "partitioning tables"),
    ("Is there experience with monitoring data quality?", "data quality checks"),
    ("Any project using retrieval or embeddings?", "sentence embeddings"),
    ("How was the chatbot tested?", "fifty hand written"),
    ("Any deep learning or computer vision work?", "convolutional neural network"),
    ("How was low quality image input handled?", "augmentation"),
    ("Has the candidate built web APIs?", "REST endpoints"),
    ("Is there any security or login work?", "JWT"),
    ("Any time series forecasting?", "ARIMA"),
    ("Has the candidate organised events?", "coding contest"),
    ("Has the candidate mentored others?", "mentored"),
    ("Has the candidate won any competitions?", "robotics"),
    ("Which spoken languages does the candidate know?", "Japanese"),
]


def main():
    with open("sample_resume.txt", encoding="utf-8") as f:
        chunks = chunk_text(f.read())
    index = build_index(chunks)

    hits_at_1 = hits_at_3 = 0
    for question, phrase in TESTS:
        found = retrieve(question, chunks, index, k=3)
        hits_at_1 += phrase in found[0]
        if any(phrase in chunk for chunk in found):
            hits_at_3 += 1
        else:
            print("Missed:", question)

    total = len(TESTS)
    print(f"Chunks: {len(chunks)}  Questions: {total}")
    print(f"Hit rate@1: {hits_at_1 / total:.0%}")
    print(f"Hit rate@3: {hits_at_3 / total:.0%}")


if __name__ == "__main__":
    main()

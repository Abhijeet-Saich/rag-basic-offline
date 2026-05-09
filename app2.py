from sentence_transformers import SentenceTransformer


model = SentenceTransformer('all-MiniLM-L6-v2');


documents = [
    "Dogs are loyal domestic animals",
    "Cats like climbing trees",
    "JavaScript is used for web development",
    "Pizza is a popular Italian food",
    "Python is widely used in AI and machine learning"
]

document_embeddings = []

for text in documents:

        embedding = model.encode(text);
        document_embeddings.append(embedding);


query = "Which programming language is used in AI?"

query_embedding = model.encode(query)

similarities = []


for i, doc_embedding in enumerate(document_embeddings):

    similarity = model.similarity([query_embedding],[doc_embedding])

    similarities.append( (documents[i], similarity.item()) )


# Sort by highest similarity
similarities.sort(
    key=lambda x: x[1],
    reverse=True
)

print("\nTop Matching Documents:\n")

for doc, score in similarities:

    print(f"Score: {score:.4f}")
    print(f"Document: {doc}")
    print()
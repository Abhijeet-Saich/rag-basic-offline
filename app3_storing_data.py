import chromadb

from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(
    path="chroma_storage"
)

# # Delete old collection if exists
# try:
#     client.delete_collection("my_documents")
# except:
#     pass

# collection = client.get_or_create_collection(
#     name="my_documents"
# )

# documents = [
#     "Dogs are loyal animals",
#     "Cats like climbing trees",
#     "Python is used for AI",
#     "JavaScript powers websites",
#     "Pizza is Italian food",
#     "TensorFlow is an ML framework",
#     "Neural networks are used in deep learning",
# ]


# for i, doc in enumerate(documents):

#     embedding = model.encode(doc).tolist()

#     collection.add(
#         documents=[doc],
#         embeddings=[embedding],
#         ids=[str(i)]
#     )

# print("Documents added successfully")



# try:
#     client.delete_collection("rag_chunks")
# except:
#     pass

# collection = client.get_or_create_collection(
#     name="rag_chunks"
# )

# document = """
# Python is a high-level programming language.

# It supports object-oriented programming.

# Machine learning is widely done using Python.

# Neural networks are important in deep learning.

# JavaScript is mainly used for web development.

# Frontend frameworks include React and Angular.

# Databases store persistent information.
# """

# chunks = document.split("\n\n")

# for i, chunk in enumerate(chunks):

#     embedding = model.encode(chunk).tolist()

#     collection.add(
#         documents=[chunk],
#         embeddings=[embedding],
#         ids=[str(i)]
#     )

# print("Chunks stored successfully")


try:
    client.delete_collection("metadata_demo")
except:
    pass

collection = client.get_or_create_collection(
    name="metadata_demo"
)

documents = [
    "Python is widely used in AI",
    "React is used for frontend development",
    "Neural networks power deep learning",
    "MySQL stores relational data"
]

metadatas = [
    {
        "category": "AI",
        "source": "ai_book.pdf",
        "page": 10
    },
    {
        "category": "Web",
        "source": "frontend_guide.pdf",
        "page": 5
    },
    {
        "category": "AI",
        "source": "deep_learning.pdf",
        "page": 22
    },
    {
        "category": "Database",
        "source": "sql_manual.pdf",
        "page": 7
    }
]

for i, doc in enumerate(documents):

    embedding = model.encode(doc).tolist()

    collection.add(
        documents=[doc],
        embeddings=[embedding],
        metadatas=[metadatas[i]],
        ids=[str(i)]
    )

print("Documents stored with metadata")
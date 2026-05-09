import chromadb

from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(
    path="chroma_storage"
)

collection = client.get_or_create_collection(
    # name="my_documents"
    # name="rag_chunks"
    name="metadata_demo"
)



query = "Which language is used for web?"

query_embedding = model.encode( query ).tolist()

# results = collection.query(
#     query_embeddings=[query_embedding],
#     n_results=3
# )

# print(results)
# print(results["documents"],results["distances"])


results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3,
    where={"category": "bkl"}
)

print(results["documents"])
import chromadb
import ollama

from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer( "all-MiniLM-L6-v2" )

# Connect to ChromaDB
client = chromadb.PersistentClient( path="chroma_storage" )

# Load collection
collection = client.get_or_create_collection( name="metadata_demo")

# User question
query = "Which language is used in AI?"

# Convert query to embedding
query_embedding = model.encode(query).tolist()

# Retrieve relevant chunks
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=2
)

# Extract retrieved documents
retrieved_docs = results["documents"][0]

print("\nRetrieved Documents:\n")

for doc in retrieved_docs:
    print(doc)
    print()

# Build context
context = "\n".join(retrieved_docs)

# Construct prompt
prompt = f"""
Answer the question using ONLY the provided context.

Context:
{context}

Question:
{query}
"""

print("\nGenerated Answer:\n")

# Send to Ollama
response = ollama.chat(
    model="llama3",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

# Print final answer
print(response["message"]["content"])
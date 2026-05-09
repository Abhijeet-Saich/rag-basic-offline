# Local Offline RAG System using Ollama + ChromaDB

A beginner-friendly fully local Retrieval-Augmented Generation (RAG) system built from scratch using:

- Ollama
- Llama 3
- ChromaDB
- Sentence Transformers
- Python

This project demonstrates how modern AI systems retrieve relevant information using embeddings and vector databases before generating grounded answers with a Large Language Model (LLM).

The entire pipeline runs locally without requiring paid APIs.

---

# What is RAG?

RAG stands for:

```text
Retrieval-Augmented Generation
```

Traditional LLMs generate answers only using information learned during training.

RAG improves this by:

1. Retrieving relevant external knowledge
2. Injecting retrieved context into the prompt
3. Generating grounded answers using that context

This allows AI systems to answer questions using:

- PDFs
- books
- company documents
- APIs
- websites
- notes
- custom datasets

without retraining the model.

---

# Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Sentence Transformers | Embedding generation |
| ChromaDB | Vector database |
| Ollama | Local LLM runtime |
| Llama3 | Local language model |

---

# High-Level Architecture

```text
User Question
      ↓
Embedding Model
      ↓
Query Vector
      ↓
ChromaDB Semantic Search
      ↓
Relevant Document Chunks
      ↓
Prompt Construction
      ↓
Ollama + Llama3
      ↓
Generated Answer
```

---

# Concepts Learned During the Project

This project teaches the core concepts behind modern RAG systems:

- embeddings
- vectors
- semantic similarity
- cosine similarity
- vector databases
- semantic retrieval
- chunking
- metadata
- prompt construction
- local LLM inference
- Retrieval-Augmented Generation

---

# Step-by-Step Pipeline Explanation

---

# 1. Document Collection

The system starts with plain text documents.

Example:

```text
Python is widely used in AI.
Neural networks power deep learning.
React is used for frontend development.
```

These documents may come from:

- PDFs
- websites
- books
- APIs
- databases
- text files

At this stage, the data is raw text.

---

# 2. Chunking

Large documents are split into smaller semantic chunks.

Example:

```text
Full Document
    ↓
Chunk 1
Chunk 2
Chunk 3
```

Chunking is important because embedding very large documents into a single vector reduces retrieval quality.

Smaller chunks:

- preserve focused meaning
- improve retrieval accuracy
- reduce semantic noise

Each chunk later receives its own embedding.

---

# 3. Embedding Generation

Each chunk is converted into a dense numerical vector called an embedding.

Example:

```text
"Python is used in AI"
↓
[0.23, -0.81, 0.44, ...]
```

This is done using a transformer embedding model.

Code Example:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

embedding = model.encode("Python is used in AI")
```

Embeddings capture semantic meaning instead of exact keywords.

Semantically similar text produces nearby vectors.

Example:

```text
dog ≈ puppy
AI ≈ machine learning
```

---

# 4. Semantic Similarity

Embeddings are compared using cosine similarity.

Cosine similarity measures how close vectors are in semantic space.

Similar meaning → vectors closer together.

Example:

```text
dog ↔ puppy → high similarity
dog ↔ table → low similarity
```

This enables semantic search instead of keyword search.

---

# 5. Storing Embeddings in ChromaDB

The generated embeddings are stored inside ChromaDB.

Each stored record contains:

- document chunk
- embedding vector
- metadata
- unique ID

Example:

```python
collection.add(
    documents=[chunk],
    embeddings=[embedding],
    ids=[id]
)
```

ChromaDB acts as semantic memory storage for the RAG system.

---

# 6. Persistence

The project uses persistent local storage.

Example:

```python
client = chromadb.PersistentClient(
    path="chroma_storage"
)
```

This means embeddings remain stored even after restarting the application.

---

# 7. Metadata

Each chunk can store structured metadata.

Example:

```python
{
    "source": "ai_book.pdf",
    "page": 10,
    "category": "AI"
}
```

Metadata enables:

- filtering
- citations
- source attribution
- access control
- auditing

Example metadata filtering:

```python
results = collection.query(
    query_embeddings=[query_embedding],
    where={"category": "AI"}
)
```

---

# 8. User Query

The user asks a question.

Example:

```text
Which language is used in AI?
```

At this stage, the query is plain text.

---

# 9. Query Embedding

The user query is converted into an embedding vector using the same embedding model.
 
Example:

```python
query_embedding = model.encode(query)
```

Now:

- documents
- user query

exist inside the same semantic vector space.

---

# 10. Semantic Retrieval

ChromaDB compares the query vector against stored document vectors.

It retrieves the nearest semantic matches.

Example:

```python
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=2
)
```

This retrieves information based on semantic meaning instead of exact keywords.

---

# 11. Context Construction

Retrieved chunks are combined into a temporary context block.

Example:

```python
context = "\n".join(retrieved_docs)
```

This context becomes external knowledge for the LLM.

---

# 12. Prompt Construction

A structured prompt is created containing:

- retrieved context
- user question
- instructions

Example:

```text
Context:
Python is widely used in AI

Question:
Which language is used in AI?
```

This step grounds the LLM response using retrieved information.

---

# 13. Ollama Integration

The project uses Ollama to run Llama3 locally.

Example:

```python
import ollama

response = ollama.chat(
    model="llama3",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)
```

Ollama provides local LLM inference without external APIs.

Advantages:

- no API costs
- no rate limits
- privacy
- offline execution
- local experimentation

---

# 14. Final Answer Generation

The LLM generates the final grounded answer using retrieved context.

Example:

```text
Python is widely used in AI and machine learning.
```

The answer is grounded because it uses retrieved knowledge instead of relying only on pretrained knowledge.

---

# Why Embeddings Matter

Traditional search relies on exact keyword matching.

Example problem:

Query:

```text
car repair
```

Document:

```text
automobile maintenance
```

Keyword search may fail.

Embeddings solve this by searching using semantic meaning instead of exact words.

---

# Why Vector Databases Matter

Without vector databases:

```text
Query
   ↓
Compare against every vector manually
```

This becomes extremely slow for large datasets.

Vector databases optimize:

- nearest-neighbor search
- vector indexing
- semantic retrieval
- metadata filtering

for millions of embeddings.

---

# Example Full Pipeline

```text
Documents
    ↓
Chunking
    ↓
Embeddings
    ↓
ChromaDB Storage
    ↓
User Query
    ↓
Query Embedding
    ↓
Semantic Retrieval
    ↓
Context Construction
    ↓
Prompt Construction
    ↓
Ollama + Llama3
    ↓
Generated Answer
```

---

# Installation

## 1. Create Virtual Environment

Windows:

```powershell
python -m venv venv
.\venv\Scripts\activate
```

---

## 2. Install Dependencies

```bash
pip install chromadb sentence-transformers ollama
```

---

## 3. Install Ollama

Download:

https://ollama.com/

Verify installation:

```bash
ollama --version
```

---

## 4. Download Llama3

```bash
ollama pull llama3
```

Verify installed models:

```bash
ollama list
```

---

# Running the Project

## Step 1 — Store Documents

```bash
python app.py
```

This:

- chunks documents
- generates embeddings
- stores vectors in ChromaDB

---

## Step 2 — Test Ollama

```bash
python app6_ollama.py
```

This verifies local LLM inference.

---

## Step 3 — Run Full RAG Pipeline

```bash
python app7_rag.py
```

This:

- retrieves semantic chunks
- builds context
- constructs prompt
- generates grounded answer

---

# Current Limitations

This is a beginner-friendly implementation.

Current limitations:

- simple chunking
- no reranking
- no hybrid search
- no streaming responses
- no conversation memory
- no advanced retrieval optimization

---

# Future Improvements

Possible future enhancements:

- recursive chunking
- overlap chunking
- reranking
- hybrid search
- FastAPI backend
- streaming responses
- conversational memory
- PDF ingestion
- website crawling
- LangChain integration
- LlamaIndex integration

---

# Key Engineering Insight

Modern AI systems are not just:

```text
LLM → answer
```

They are usually:

```text
Embeddings
+
Vector Database
+
Retrieval System
+
Prompt Construction
+
LLM Reasoning
```

This separation of responsibilities is foundational in production AI systems.

---

# Learning Outcomes

After building this project, the following concepts are understood:

- embeddings
- semantic search
- vector databases
- chunking
- metadata filtering
- prompt engineering
- local LLM inference
- Retrieval-Augmented Generation architecture

---

# License

MIT License
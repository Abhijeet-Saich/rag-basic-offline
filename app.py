from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")


embd1 = model.encode("Puppy")
embd2 = model.encode("Dog")
embd3 = model.encode("Table")
embd4 = model.encode("Cat")

simi1 = model.similarity([embd2], [embd1])
simi2 = model.similarity([embd2], [embd3])
simi3 = model.similarity([embd2], [embd4])

print("dog vs puppy:", simi1)
print("dog vs cat", simi3)
print("dog vs table:", simi2)
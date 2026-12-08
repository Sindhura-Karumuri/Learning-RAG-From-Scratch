
documents = [
    "Machine learning allows computers to learn patterns from data.",
    "Deep learning is a subset of machine learning that uses neural networks.",
    "Natural language processing helps computers understand human language.",
    "Artificial intelligence enables machines to perform tasks that usually require human intelligence.",
    "Computer vision allows machines to understand images and videos."
]

from sentence_transformers import SentenceTransformer
import chromadb

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create persistent ChromaDB client
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# Get existing collection or create a new one
collection = client.get_or_create_collection(
    name="ai_knowledge"
)

# Generate document embeddings
embeddings = model.encode(documents).tolist()

# Store or update documents
collection.upsert(
    documents=documents,
    embeddings=embeddings,
    ids=[f"id_{i}" for i in range(len(documents))]
)

print("Documents stored successfully!")

# User query
query = "How do computers learn from data?"

# Generate query embedding
query_embedding = model.encode(query).tolist()

# Perform semantic search
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

# Display retrieved documents and distances
for i, doc in enumerate(results["documents"][0]):
    distance = results["distances"][0][i]

    print(f"\nResult {i+1}")
    print("Document:", doc)
    print("Distance:", distance)
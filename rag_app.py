
import requests
import chromadb
from sentence_transformers import SentenceTransformer

# Prepare knowledge base

documents = [
    "Machine learning allows computers to learn patterns from data.",
    "Deep learning is a subset of machine learning that uses neural networks.",
    "Natural language processing helps computers understand human language.",
    "Artificial intelligence enables machines to perform tasks that usually require human intelligence.",
    "Computer vision allows machines to understand images and videos.",
    "Supervised learning uses labeled data to train machine learning models.",
    "Unsupervised learning discovers patterns in unlabeled data."
]

# Load embedding model

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to ChromaDB

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="rag_knowledge"
)

# Store documents

embeddings = model.encode(documents).tolist()

collection.upsert(
    documents=documents,
    embeddings=embeddings,
    ids=[f"rag_{i}" for i in range(len(documents))]
)

print("Knowledge base ready!")

# Get user question

query = input("\nEnter your question: ")

# Generate query embedding

query_embedding = model.encode(query).tolist()

# Retrieve relevant documents

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

retrieved_docs = results["documents"][0]

print("\nRetrieved Documents:")

for doc in retrieved_docs:
    print("-", doc)

# Create augmented prompt

context = "\n".join(retrieved_docs)

prompt = f"""
You are a helpful AI assistant.

Answer the question using only the
information provided in the context.

If the context does not contain the answer,
clearly state that the information is insufficient.

Context:
{context}

Question:
{query}

Answer:
"""

# Generate answer using Ollama

print("\nGenerating answer...")

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "llama3.2:3b",
        "prompt": prompt,
        "stream": False
    },
    timeout=180
)

response.raise_for_status()

answer = response.json()["response"]

# Display final answer


print("\nFinal Answer:")
print(answer)
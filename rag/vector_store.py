
import chromadb
from pathlib import Path

from rag.embeddings import generate_embeddings


# Get project directory
BASE_DIR = Path(__file__).resolve().parent

# Create persistent ChromaDB database
client = chromadb.PersistentClient(
    path=str(BASE_DIR / "chroma_db")
)


# Create or connect to collection
collection = client.get_or_create_collection(
    name="autinspect_knowledge",
    metadata={"hnsw:space": "cosine"}
)


def store_embeddings():

    # Generate chunks and embeddings
    chunks, embeddings = generate_embeddings()

    if not chunks:
        print("No chunks available to store.")
        return

    # Store chunks in ChromaDB
    collection.upsert(

        ids=[
            f"{chunk['category']}_{chunk['source']}_{chunk['chunk_id']}"
            for chunk in chunks
        ],

        documents=[
            chunk["content"]
            for chunk in chunks
        ],

        embeddings=embeddings.tolist(),

        metadatas=[
            {
                "source": chunk["source"],
                "category": chunk["category"],
                "chunk_id": chunk["chunk_id"]
            }
            for chunk in chunks
        ]
    )

    print("\nEmbeddings stored successfully!")

    print("Total records:", collection.count())


# Test vector storage
if __name__ == "__main__":

    store_embeddings()

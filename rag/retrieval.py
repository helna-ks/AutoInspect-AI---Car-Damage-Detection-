
import chromadb
from pathlib import Path

from sentence_transformers import SentenceTransformer


# Get project directory
BASE_DIR = Path(__file__).resolve().parent


# Connect to persistent ChromaDB
client = chromadb.PersistentClient(
    path=str(BASE_DIR / "chroma_db")
)


# Connect to existing collection
collection = client.get_collection(
    name="autinspect_knowledge"
)


# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def retrieve_documents(query, top_k=3):

    # Convert user question into embedding
    query_embedding = model.encode(query).tolist()

    # Search for relevant documents
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count())
    )

    return results


# Test document retrieval
if __name__ == "__main__":

    question = "What are the common causes of car cracks?"

    results = retrieve_documents(question)

    print("\nUser question:", question)

    print("\nRetrieved documents:")

    if results["documents"] and results["documents"][0]:

        for i, document in enumerate(results["documents"][0]):

            print(f"\nResult {i + 1}:")
            print(document)

            metadata = results["metadatas"][0][i]

            print("Source:", metadata["source"])
            print("Category:", metadata["category"])

    else:
        print("No relevant documents found.")

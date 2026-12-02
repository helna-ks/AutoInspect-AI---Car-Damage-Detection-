
from sentence_transformers import SentenceTransformer

from rag.chunking import chunk_documents


# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def generate_embeddings():

    # Generate document chunks
    chunks = chunk_documents()

    # Extract text from chunks
    texts = [chunk["content"] for chunk in chunks]

    # Generate embeddings
    embeddings = model.encode(
        texts,
        show_progress_bar=True
    )

    return chunks, embeddings


# Test embedding generation
if __name__ == "__main__":

    chunks, embeddings = generate_embeddings()

    print("\nEmbedding generation completed!")

    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)

    print("\nFirst embedding:")
    print(embeddings[0])

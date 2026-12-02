
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.load_documents import load_documents


# Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)


def chunk_documents():

    # Load documents
    documents = load_documents()

    chunks = []

    # Process each document
    for document in documents:

        # Split document content
        split_texts = text_splitter.split_text(
            document["content"]
        )

        # Store each chunk
        for index, text in enumerate(split_texts):

            chunks.append({
                "content": text,
                "source": document["source"],
                "category": document["category"],
                "chunk_id": index
            })

    return chunks


# Test chunking
if __name__ == "__main__":

    documents = load_documents()

    chunks = chunk_documents()

    print("Total documents:", len(documents))
    print("Total chunks:", len(chunks))

    if chunks:

        print("\nFirst chunk:")
        print(chunks[0]["content"])

        print("\nChunk information:")
        print("Source:", chunks[0]["source"])
        print("Category:", chunks[0]["category"])
        print("Chunk ID:", chunks[0]["chunk_id"])

    else:
        print("No chunks generated. Check your document contents.")

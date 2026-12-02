
from pathlib import Path


# Get the current file location
BASE_DIR = Path(__file__).parent

# Documents folder location
DOCUMENTS_DIR = BASE_DIR / "documents"


def load_documents():

    documents = []

    # Check whether documents folder exists
    if not DOCUMENTS_DIR.exists():
        print("Documents folder not found!")
        return documents

    # Find all TXT files, including subfolders
    for file_path in DOCUMENTS_DIR.rglob("*.txt"):

        # Read document content
        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read().strip()

        # Skip empty files
        if not content:
            print("Empty document:", file_path.name)
            continue

        # Get category from parent folder
        category = file_path.parent.name

        # Store document information
        documents.append({
            "content": content,
            "source": file_path.name,
            "category": category
        })

    return documents


# Test document loading
if __name__ == "__main__":

    docs = load_documents()

    print("Total documents loaded:", len(docs))

    for doc in docs:

        print("\nCategory:", doc["category"])
        print("Source:", doc["source"])
        print("Content length:", len(doc["content"]))
        print("-" * 40)

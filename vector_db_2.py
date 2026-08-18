import hashlib
from pathlib import Path

import chromadb
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from unstructured.partition.pdf import partition_pdf

persist_directory = "./chroma_db"
SOURCE_DIR = Path(__file__).parent / "source_files"
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def ingest_pdf(pdf_path: str | Path):
    """Parse a single PDF (including tables) and upsert chunks into the database."""
    pdf_path = Path(pdf_path)
    print(f"Parsing PDF: {pdf_path.name} using Unstructured...")

    # 1. Partition the PDF locally
    # strategy="hi_res" enables computer vision models to accurately detect tables and layouts
    elements = partition_pdf(
        filename=str(pdf_path),
        strategy="auto",
        extract_images_in_pdf=True,
        infer_table_structure=True # Extracts tables cleanly
    )

    # 2. Convert Unstructured elements into LangChain Documents with Metadata
    docs = []
    for el in elements:
        # Unstructured categorizes elements (e.g., 'Title', 'NarrativeText', 'Table')
        category = getattr(el, "category", "Text")
        page_number = el.metadata.page_number if el.metadata and hasattr(el.metadata, "page_number") else None

        docs.append(
            Document(
                page_content=str(el),
                metadata={
                    "source": pdf_path.name,
                    "category": category,
                    "page": page_number
                }
            )
        )

    # 3. Optional: If elements are still too large, run them through your text splitter
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    split_docs = text_splitter.split_documents(docs)

    contents = [doc.page_content for doc in split_docs]
    metadatas = [doc.metadata for doc in split_docs]
    
    # Add index 'i' to the string before hashing to ensure 100% unique IDs
    ids = [
        hashlib.md5(f"{pdf_path}_{i}_{content}".encode("utf-8")).hexdigest()
        for i, content in enumerate(contents)
    ]
    
    print(f"Embedding {len(contents)} chunks...")
    precomputed_embeddings = embeddings.embed_documents(contents)

    # 4. Upsert into ChromaDB
    client = chromadb.PersistentClient(path=persist_directory)
    collection = client.get_or_create_collection(name="langchain")
    
    collection.upsert(
        ids=ids, 
        documents=contents, 
        embeddings=precomputed_embeddings,
        metadatas=metadatas
    )
    print(f"Ingestion complete for {pdf_path.name} ({len(contents)} chunks).")


def ingest_directory(source_dir: str | Path = SOURCE_DIR):
    """Ingest all PDF files from a directory into the vector database."""
    source_dir = Path(source_dir)
    pdf_files = sorted(source_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {source_dir}")
        return

    print(f"Found {len(pdf_files)} PDF(s) in {source_dir}")
    for pdf_path in pdf_files:
        ingest_pdf(pdf_path)
    print("All PDFs ingested.")


if __name__ == "__main__":
    ingest_directory()

# --- THIS PART RUNS ON IMPORT FOR APP.PY ---
vectorstore = Chroma(
    persist_directory=persist_directory,
    embedding_function=embeddings
)
retriever = vectorstore.as_retriever()
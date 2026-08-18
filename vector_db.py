import hashlib
import chromadb
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

persist_directory = "./chroma_db"
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def ingest_data():
    """Run this only when you want to update your database."""
    text_data = """Dubai Real Estate Market Overview:
    The Dubai residential market maintains strong momentum, driven by high demand for both off-plan and ready properties. Key Highlights. Off-plan properties continue to lead market activity, representing around 70% to 72% of total transaction volume. Major developers like Emaar, Damac, and Binghatti drive significant primary market sales.
    Average price per square foot citywide sits around AED 1,759, showing steady year-on-year growth. Villa segments continue to outperform apartments in terms of capital appreciation due to limited land supply in prime areas like Palm Jumeirah, Jumeirah, and Emirates Hills.Popular communities for apartments include Downtown Dubai, Business Bay, Dubai Marina, and Jumeirah Village Circle (JVC), each offering varying yields between 5.5% and 7%.Mortgage transactions have also seen a healthy increase, though cash transactions still dominate a large portion of secondary market resales."""

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    docs = text_splitter.create_documents([text_data])

    contents = [doc.page_content for doc in docs]
    ids = [hashlib.md5(content.encode('utf-8')).hexdigest() for content in contents]
    precomputed_embeddings = embeddings.embed_documents(contents)

    client = chromadb.PersistentClient(path=persist_directory)
    collection = client.get_or_create_collection(name="langchain")
    collection.upsert(ids=ids, documents=contents, embeddings=precomputed_embeddings)
    print("Ingestion complete. Database updated.")

# OPTIONAL: Uncomment the line below ONLY when you are explicitly updating your source data text file
ingest_data()

# --- THIS PART RUNS ON IMPORT FOR APP.PY ---
# It just connects to what's already saved on disk without re-running ingestion
vectorstore = Chroma(
    persist_directory=persist_directory,
    embedding_function=embeddings
)
retriever = vectorstore.as_retriever()
import random
import sys
import types
from pathlib import Path
import pandas as pd

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.testset import TestsetGenerator
from langchain_huggingface import HuggingFaceEmbeddings

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["JOBLIB_START_METHOD"] = "loky"

# Force single-threading for underlying math libraries
import torch
torch.set_num_threads(1)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SOURCE_DIR = Path("./source_files")  # Adjust to your folder containing the 12 PDFs
OUTPUT_CSV = "golden_testset.csv"
TESTSET_SIZE = 10
MODEL_NAME = "qwen2.5:32b"  # Change to qwen2.5:32b or llama3.1:8b if downloaded
HF_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ---------------------------------------------------------------------------
# 2. Load Raw PDF Documents (Page-Level with Metadata)
# ---------------------------------------------------------------------------
def load_raw_pdf_pages(source_dir: Path) -> list[Document]:
    pdf_files = list(source_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {source_dir.resolve()}")

    raw_docs: list[Document] = []
    print(f"Loading {len(pdf_files)} PDF(s) from {source_dir}...")

    for pdf_path in pdf_files:
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()
        for page in pages:
            # Strip extra whitespace and ensure page has meaningful text (> 50 words)
            cleaned_text = page.page_content.strip()
            if len(cleaned_text.split()) > 50:
                page.page_content = cleaned_text
                # Clean up file path to just the filename for readable tracing
                page.metadata["source_file"] = Path(page.metadata.get("source", pdf_path.name)).name
                page.metadata["page_number"] = page.metadata.get("page", 0) + 1  # 1-indexed page
                raw_docs.append(page)

    print(f"Extracted {len(raw_docs)} valid raw PDF pages.")
    return raw_docs


raw_pages = load_raw_pdf_pages(SOURCE_DIR)

# Sample representative pages to balance runtime and coverage
sample_size = min(7, len(raw_pages))
sampled_pages = random.sample(raw_pages, sample_size)
print(f"Sampled {len(sampled_pages)} full pages for test set generation.")

# ---------------------------------------------------------------------------
# 3. Initialize Ollama Models & Ragas Generator
# ---------------------------------------------------------------------------
generator_llm = LangchainLLMWrapper(
    ChatOllama(model=MODEL_NAME, temperature=0.1)
)

# Embeddings handled directly by HuggingFace (identical to ChromaDB ingestion)
hf_embeddings = HuggingFaceEmbeddings(model_name=HF_EMBEDDING_MODEL)
generator_embeddings = LangchainEmbeddingsWrapper(hf_embeddings)

generator = TestsetGenerator(
    llm=generator_llm,
    embedding_model=generator_embeddings,
)

# ---------------------------------------------------------------------------
# 4. Generate Testset from Raw Pages
# ---------------------------------------------------------------------------
print(f"Synthesizing {TESTSET_SIZE} test samples using {MODEL_NAME}...")
dataset = generator.generate_with_chunks(
    chunks=sampled_pages,
    testset_size=TESTSET_SIZE,
)

# ---------------------------------------------------------------------------
# 5. Format & Trace Source Document / Page
# ---------------------------------------------------------------------------
df = dataset.to_pandas()

# Normalize Ragas column names for evaluate_rag.py
df.rename(
    columns={"user_input": "question", "reference": "ground_truth"},
    inplace=True,
)

# Trace back source filename and page number from reference context
def resolve_provenance(row):
    ref_contexts = row.get("reference_contexts", [])
    if isinstance(ref_contexts, list) and len(ref_contexts) > 0:
        snippet = ref_contexts[0][:200]  # First 200 chars to find match
        for doc in sampled_pages:
            if snippet in doc.page_content or doc.page_content[:200] in snippet:
                return pd.Series([doc.metadata.get("source_file"), doc.metadata.get("page_number")])
    return pd.Series(["Unknown", "Unknown"])

if "reference_contexts" in df.columns:
    df[["source_file", "source_page"]] = df.apply(resolve_provenance, axis=1)

# Reorder columns for easy human inspection
core_cols = ["question", "ground_truth", "source_file", "source_page", "reference_contexts"]
final_cols = [col for col in core_cols if col in df.columns] + [
    col for col in df.columns if col not in core_cols
]
df = df[final_cols]

df.to_csv(OUTPUT_CSV, index=False)
print(f"\nSuccessfully generated {len(df)} test samples and saved to '{OUTPUT_CSV}'.")
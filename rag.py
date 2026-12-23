"""Core RAG logic: read text, split it into chunks, embed, and retrieve."""
import io

import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Small, free embedding model that runs on your own laptop
embedder = SentenceTransformer("all-MiniLM-L6-v2")


def read_file(filename, data):
    """Return the text of an uploaded .pdf or .txt file."""
    if filename.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return data.decode("utf-8", errors="ignore")


def chunk_text(text, size=40, overlap=10):
    """Split text into pieces of `size` words. Neighbours share `overlap` words."""
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def build_index(chunks):
    """Turn chunks into vectors and store them in a FAISS index."""
    vectors = embedder.encode(chunks, normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])  # inner product = cosine similarity here
    index.add(vectors)
    return index


def retrieve(query, chunks, index, k=3):
    """Return the k chunks most similar to the query."""
    query_vector = embedder.encode([query], normalize_embeddings=True)
    _, ids = index.search(query_vector, min(k, len(chunks)))
    return [chunks[i] for i in ids[0]]

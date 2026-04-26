import os
from app.vector_store import FAISS_INDEX, DOC_STORE, save_vector_store
from app.text_splitter import split_text
from app.embedder import get_embeddings

def process_document(text: str):
    # Clear old vector store files to avoid stale data
    if os.path.exists(FAISS_INDEX):
        os.remove(FAISS_INDEX)
    if os.path.exists(DOC_STORE):
        os.remove(DOC_STORE)

    # Split the input text into chunks for embedding
    chunks = split_text(text)
    print(f"[INFO] Number of chunks to embed: {len(chunks)}")

    # Get embeddings for each chunk
    embeddings = get_embeddings(chunks)

    # Save embeddings and text chunks to vector store
    save_vector_store(embeddings, chunks)
    print("[INFO] Vector store saved successfully.")

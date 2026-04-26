import faiss     #imports Facebook/Meta’s FAISS library for fast vector similarity search.
import os
import pickle    #Python serialization module used here to save/load the list of texts (document store). Note: pickle is not safe for untrusted data.
import numpy as np
from typing import List

FAISS_INDEX = "vector_index.faiss"  #filenames where the FAISS index and the document texts will be written on disk (relative to current working directory).
DOC_STORE = "doc_store.pkl"

def save_vector_store(embeddings: List[List[float]], texts: List[str]):   #Declares a function that accepts embeddings (list of vectors) and texts (list of corresponding strings). They must be the same length and aligned by index.
    dim = len(embeddings[0])  #dim is the dimensionality of the vectors (number of float values per embedding). This uses the first embedding to infer dimension.
    index = faiss.IndexFlatL2(dim)  #Creates a FAISS index that uses flat (brute-force) L2 distance search. IndexFlatL2 stores vectors in RAM and computes exact nearest neighbors using squared Euclidean distance. It expects float32 vectors of shape (N, dim).
    index.add(np.array(embeddings).astype("float32"))   #vecotrthe index. After this, index.ntotal will equal the number of embeddings added.
    
    faiss.write_index(index, FAISS_INDEX) #Writes the index binary to disk at the path given by FAISS_INDEX. This allows you to later reload the index without recomputing.

    with open(DOC_STORE, "wb") as f:  #Opens doc_store.pkl for binary write and writes the texts list using pickle. This stores the actual string contents that correspond to each vector, in the same order as they were added to the FAISS index.
        pickle.dump(texts, f)

def load_vector_store():
    if not os.path.exists(FAISS_INDEX) or not os.path.exists(DOC_STORE):
        return None, None

    index = faiss.read_index(FAISS_INDEX)   #Reads the FAISS index from disk and recreates the in-memory index object.
    with open(DOC_STORE, "rb") as f:    #Loads the pickled texts list and returns the pair (index, texts).
        texts = pickle.load(f)
    return index, texts

def query_vector_store(query_vector: List[float], top_k: int = 3):
    index, texts = load_vector_store()
    if index is None:
        return []

    D, I = index.search(np.array([query_vector]).astype("float32"), top_k)
    return [texts[i] for i in I[0]]


#save_vector_store(...) → Saving / Creating the store
#This function creates a new FAISS index from embeddings and saves both the index and the original texts to disk.
#Think of it as the write function.



#load_vector_store() → Loading / Using the store
#This function reloads the FAISS index and the texts back into memory when your app starts, so you can do searches.
#Think of it as the read function.
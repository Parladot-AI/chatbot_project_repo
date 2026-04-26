from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

#The parameter is chunks: List[str]
#That means the input should be a Python list of strings.
def get_embeddings(chunks: List[str]) -> List[List[float]]:
    return model.encode(chunks).tolist()  #converts each string into an embedding vector (a list of floating-point numbers representing meaning of the text).

#.tolist() converts the NumPy array to a list of lists of floats.


#Input: List[str] → ["sentence1", "sentence2", ...]

#Output: List[List[float]] → [[embedding1], [embedding2], ...]
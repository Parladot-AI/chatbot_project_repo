import os   #used (or intended) to read env vars like your API key
from openai import OpenAI
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from app.vector_store import query_vector_store

# Load the same embedding model
load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Get OpenRouter API Key securely
#OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")  # Or hardcode for dev only
#LLM_MODEL tells OpenRouter which hosted LLM to use for generation.
def get_answer(query: str) -> str:
    # Step 1: Embed the query
    query_embedding = model.encode(query)

    # Step 2: Get top relevant chunks
    relevant_chunks = query_vector_store(query_embedding)

    if not relevant_chunks:
        return "❌ Sorry, I couldn't find any relevant information."

    # Step 3: Combine relevant context
    context = "\n\n".join(relevant_chunks[:5])  # You can control how many to use

    # Step 4: Prepare prompt
    user_prompt = f"""
Use the following context to answer the question.

Context:
{context}

Question:
{query}
"""
    # Step 5: Call OpenRouter API
    response = client.chat.completions.create(
        model="gpt-4o-mini",   # you can change model here
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant. Answer only using the given context."
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]
    )

    return response.choices[0].message.content.strip()
#model = SentenceTransformer("all-MiniLM-L6-v2")
#Loads the all-MiniLM-L6-v2 embedding model (by default on CPU) into memory once at import time.
#Output vectors are typically 384-dim float arrays.
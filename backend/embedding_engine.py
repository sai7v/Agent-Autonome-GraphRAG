"""
Embedding Engine Module
Wraps the Gemini embedding API with rate limiting and retry logic.
"""

import time
from google import genai
from backend.config import settings


# Initialize the Gemini client
client = genai.Client(api_key=settings.GEMINI_API_KEY)

# Rate limiting: Gemini free tier = 100 requests/min for embeddings
# We batch by 100 texts per request, and add delays between batches
BATCH_SIZE = 50  # texts per API call
DELAY_BETWEEN_BATCHES = 1.5  # seconds between API calls
MAX_RETRIES = 3


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for a list of texts using Gemini.
    Processes in batches with rate limiting and retry logic.
    Returns a list of embedding vectors.
    """
    all_embeddings = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        
        for attempt in range(MAX_RETRIES):
            try:
                result = client.models.embed_content(
                    model=settings.EMBEDDING_MODEL,
                    contents=batch,
                )
                for embedding in result.embeddings:
                    all_embeddings.append(embedding.values)
                break  # Success, exit retry loop
                
            except Exception as e:
                error_str = str(e)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    # Extract retry delay if available, otherwise use exponential backoff
                    wait_time = (attempt + 1) * 15  # 15s, 30s, 45s
                    print(f"[Embeddings] Rate limited, waiting {wait_time}s (attempt {attempt+1}/{MAX_RETRIES})...")
                    time.sleep(wait_time)
                else:
                    print(f"[Embeddings] Error: {e}")
                    if attempt == MAX_RETRIES - 1:
                        raise
                    time.sleep(2)
        
        # Delay between batches to avoid rate limiting
        if i + BATCH_SIZE < len(texts):
            print(f"[Embeddings] Batch {i // BATCH_SIZE + 1} done, waiting {DELAY_BETWEEN_BATCHES}s...")
            time.sleep(DELAY_BETWEEN_BATCHES)

    return all_embeddings


def embed_query(query: str) -> list[float]:
    """
    Generate embedding for a single query with retry logic.
    """
    for attempt in range(MAX_RETRIES):
        try:
            result = client.models.embed_content(
                model=settings.EMBEDDING_MODEL,
                contents=[query],
            )
            return result.embeddings[0].values
        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                wait_time = (attempt + 1) * 10
                print(f"[Embeddings] Rate limited on query, waiting {wait_time}s...")
                time.sleep(wait_time)
            else:
                if attempt == MAX_RETRIES - 1:
                    raise
                time.sleep(2)
    
    raise RuntimeError("Failed to generate query embedding after retries")

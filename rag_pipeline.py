 # Full RAG pipeline: embed query, retrieve from Chroma Cloud, and answer with Azure OpenAI.
import os
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb
import openai

WORKDIR = Path(__file__).parent
load_dotenv(WORKDIR / ".env")

# Chroma Cloud settings
CHROMA_API_KEY = os.environ.get("CHROMA_API_KEY")
CHROMA_TENANT = os.environ.get("CHROMA_TENANT")
CHROMA_DATABASE = os.environ.get("CHROMA_DATABASE", "HadithGPT")
CHROMA_COLLECTION = os.environ.get("CHROMA_COLLECTION", "hadiths")

# Azure OpenAI settings
AZURE_OPENAI_API_KEY = os.environ.get("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_API_VERSION = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-04-01-preview")
AZURE_OPENAI_ENDPOINT = os.environ.get("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_DEPLOYMENT = os.environ.get("AZURE_OPENAI_DEPLOYMENT")
AZURE_OPENAI_MODEL = os.environ.get("AZURE_OPENAI_MODEL")

# Embedding model
MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en")
TOP_K = int(os.environ.get("TOP_K", "5"))


def embed_query(model: SentenceTransformer, text: str) -> List[float]:
    """Embed query text using BGE-small model."""
    return model.encode([text], normalize_embeddings=True).tolist()[0]


def retrieve_context(collection, query_embedding: List[float], top_k: int = TOP_K) -> List[Dict[str, Any]]:
    """Retrieve relevant hadiths from Chroma Cloud."""
    res = collection.query(
        query_embeddings=[query_embedding], 
        n_results=top_k, 
        include=["documents", "metadatas", "distances"]
    )
    
    contexts = []
    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    
    for id_, doc, meta, dist in zip(ids, docs, metas, dists):
        contexts.append({
            "id": id_,
            "text": doc,
            "metadata": meta,
            "distance": dist
        })
    
    return contexts


def format_context(contexts: List[Dict[str, Any]]) -> str:
    """Format retrieved contexts for LLM prompt."""
    formatted = []
    for i, ctx in enumerate(contexts, 1):
        meta = ctx["metadata"]
        hadith_id = meta.get("hadith_id", ctx["id"])
        narrator = meta.get("narrator", "Unknown")
        volume = meta.get("volume", "?")
        book = meta.get("book", "?")
        number = meta.get("number", "?")
        
        formatted.append(f"""
Hadith {i} (Volume {volume}, Book {book}, Number {number}):
Narrated by: {narrator}
Text: {ctx['text']}
---""")
    
    return "\n".join(formatted)


def generate_response(client, query: str, context: str) -> str:
    """Generate response using Azure OpenAI with retrieved context."""
    system_prompt = """You are an Islamic scholar assistant specializing in Hadith from Sahih Bukhari. 
Your role is to provide accurate, helpful answers based on the authentic hadiths provided as context.

Guidelines:
- Base your answers strictly on the provided hadiths
- If the context doesn't contain relevant information, say so clearly
- Provide the hadith references (Volume, Book, Number) when citing
- Be respectful and scholarly in your tone
- If multiple hadiths address the question, synthesize them appropriately"""

    user_prompt = f"""Question: {query}

Context from Sahih Bukhari:
{context}

Please provide a comprehensive answer based on the above hadiths."""

    try:
        response = client.ChatCompletion.create(
            engine=AZURE_OPENAI_DEPLOYMENT,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,
            max_tokens=1000
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error generating response: {e}"


def main():
    # Validate environment variables
    if not all([CHROMA_API_KEY, CHROMA_TENANT]):
        raise RuntimeError("Set CHROMA_API_KEY and CHROMA_TENANT in .env")
    
    if not all([AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT]):
        raise RuntimeError("Set Azure OpenAI credentials in .env")

    # Initialize embedding model
    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME, trust_remote_code=True)

    # Initialize Chroma Cloud client
    print("Connecting to Chroma Cloud...")
    client = chromadb.CloudClient(
        api_key=CHROMA_API_KEY,
        tenant=CHROMA_TENANT,
        database=CHROMA_DATABASE,
    )
    collection = client.get_collection(CHROMA_COLLECTION)

    # Initialize Azure OpenAI client
    print("Connecting to Azure OpenAI...")
    openai.api_type = "azure"
    openai.api_base = AZURE_OPENAI_ENDPOINT
    openai.api_version = AZURE_OPENAI_API_VERSION
    openai.api_key = AZURE_OPENAI_API_KEY
    
    azure_client = openai

    # Get query
    query = os.environ.get("TEST_QUERY") or "What is the ruling on fasting if someone is traveling?"
    print(f"\nQuery: {query}")

    # Step 1: Embed query
    print("Embedding query...")
    query_embedding = embed_query(model, query)

    # Step 2: Retrieve context
    print(f"Retrieving top {TOP_K} relevant hadiths...")
    contexts = retrieve_context(collection, query_embedding, TOP_K)
    
    print(f"Retrieved {len(contexts)} hadiths:")
    for i, ctx in enumerate(contexts, 1):
        meta = ctx["metadata"]
        hadith_id = meta.get("hadith_id", ctx["id"])
        print(f"  {i}. {hadith_id} (distance: {ctx['distance']:.4f})")

    # Step 3: Format context
    formatted_context = format_context(contexts)

    # Step 4: Generate response
    print("\nGenerating response with Azure OpenAI...")
    response = generate_response(azure_client, query, formatted_context)

    print(f"\n{'='*60}")
    print("RESPONSE:")
    print(f"{'='*60}")
    print(response)
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

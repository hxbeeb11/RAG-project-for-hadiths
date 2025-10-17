 # Embeds a test query with BGE and queries Chroma Cloud to print nearest hadiths.
import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb

WORKDIR = Path(__file__).parent
load_dotenv(WORKDIR / ".env")

CHROMA_API_KEY = os.environ.get("CHROMA_API_KEY")
CHROMA_TENANT = os.environ.get("CHROMA_TENANT")
CHROMA_DATABASE = os.environ.get("CHROMA_DATABASE", "HadithGPT")
CHROMA_COLLECTION = os.environ.get("CHROMA_COLLECTION", "hadiths")

MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en")
TOP_K = int(os.environ.get("TOP_K", "5"))


def embed(model: SentenceTransformer, text: str) -> List[float]:
    return model.encode([text], normalize_embeddings=True).tolist()[0]


def main() -> None:
    if not CHROMA_API_KEY or not CHROMA_TENANT:
        raise RuntimeError("Set CHROMA_API_KEY and CHROMA_TENANT in .env")

    model = SentenceTransformer(MODEL_NAME, trust_remote_code=True)

    client = chromadb.CloudClient(
        api_key=CHROMA_API_KEY,
        tenant=CHROMA_TENANT,
        database=CHROMA_DATABASE,
    )
    collection = client.get_collection(CHROMA_COLLECTION)

    query = os.environ.get("TEST_QUERY") or "What is the ruling on fasting if someone is traveling?"
    vec = embed(model, query)

    res = collection.query(query_embeddings=[vec], n_results=TOP_K, include=["documents", "metadatas", "distances"])  # valid include set

    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    for i, (id_, doc, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
        snippet = (doc[:300] + "...") if len(doc) > 300 else doc
        print(f"#{i} id={id_} dist={dist:.4f}")
        print(f"meta: {meta}")
        print(snippet)
        print()


if __name__ == "__main__":
    main()

 # Streams hadiths from JSONL, auto-chunks oversized texts, embeds with BGE, and uploads to Chroma Cloud.
import os
import time
from pathlib import Path
from typing import List, Dict, Any, Iterator, Tuple

import orjson
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import chromadb
from dotenv import load_dotenv

WORKDIR = Path(__file__).parent
INPUT_JSONL = WORKDIR / "data" / "hadiths.jsonl"
STATE_PATH = WORKDIR / "data" / "upload_state.json"

# Load .env from project root
load_dotenv(WORKDIR / ".env")

# Disable Chroma telemetry noise
os.environ.setdefault("CHROMA_TELEMETRY_ENABLED", "false")

# Environment variables to be set by user
CHROMA_API_KEY = os.environ.get("CHROMA_API_KEY")
CHROMA_TENANT = os.environ.get("CHROMA_TENANT")  # must be your tenant ID (UUID)
CHROMA_DATABASE = os.environ.get("CHROMA_DATABASE", "HadithGPT")
CHROMA_COLLECTION = os.environ.get("CHROMA_COLLECTION", "hadiths")

MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en")
BATCH_SIZE = int(os.environ.get("EMBED_BATCH", "128"))
MAX_RETRIES = int(os.environ.get("CHROMA_MAX_RETRIES", "3"))
RETRY_BACKOFF_SEC = float(os.environ.get("CHROMA_RETRY_BACKOFF", "1.5"))

# Chroma Cloud document size limit (bytes). Keep a margin under 16384.
MAX_DOC_BYTES = int(os.environ.get("CHROMA_MAX_DOC_BYTES", "15000"))
TARGET_CHUNK_BYTES = int(os.environ.get("CHROMA_TARGET_CHUNK_BYTES", "1200"))


def count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for _ in f)


def iter_jsonl_batches(path: Path, start_index: int, batch_size: int) -> Iterator[Tuple[int, List[Dict[str, Any]]]]:
    """Yield (start_idx_of_batch, records_batch) from JSONL without loading the whole file."""
    batch: List[Dict[str, Any]] = []
    with path.open("rb") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            if i < start_index:
                continue
            obj = orjson.loads(line)
            batch.append(obj)
            if len(batch) >= batch_size:
                yield i + 1 - len(batch), batch
                batch = []
    if batch:
        # Yield any remaining records at EOF
        yield start_index, batch


def save_state(idx: int) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_bytes(orjson.dumps({"next_index": idx}))


def load_state() -> int:
    if not STATE_PATH.exists():
        return 0
    try:
        return int(orjson.loads(STATE_PATH.read_bytes()).get("next_index", 0))
    except Exception:
        return 0


def add_with_retries(collection, ids: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]], documents: List[str]) -> None:
    attempt = 0
    while True:
        try:
            collection.add(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)
            return
        except Exception as e:
            attempt += 1
            if attempt > MAX_RETRIES:
                raise
            sleep_s = RETRY_BACKOFF_SEC ** attempt
            print(f"Chroma add() failed (attempt {attempt}/{MAX_RETRIES}): {e}. Retrying in {sleep_s:.2f}s...")
            time.sleep(sleep_s)


def _utf8_len(s: str) -> int:
    return len(s.encode("utf-8"))


def _split_by_sentences(text: str) -> List[str]:
    # Simple sentence splitter without extra deps
    import re as _re
    parts = _re.split(r"(?<=[\.\!\?])\s+", text)
    # Merge tiny fragments caused by abbreviations
    merged: List[str] = []
    for p in parts:
        if not merged:
            merged.append(p)
            continue
        if _utf8_len(p) < 40 and _utf8_len(merged[-1]) < 200:
            merged[-1] = (merged[-1] + " " + p).strip()
        else:
            merged.append(p)
    return [p for p in merged if p.strip()]


def chunk_text_by_bytes(text: str, max_bytes: int, target_bytes: int) -> List[str]:
    if _utf8_len(text) <= max_bytes:
        return [text]
    sentences = _split_by_sentences(text)
    chunks: List[str] = []
    current: List[str] = []
    current_bytes = 0
    for s in sentences:
        s_bytes = _utf8_len(s)
        # If a single sentence is too big, hard-split it by bytes
        if s_bytes > max_bytes:
            # Flush current first
            if current:
                chunks.append(" ".join(current).strip())
                current, current_bytes = [], 0
            # Hard split s
            buf = s
            while _utf8_len(buf) > max_bytes:
                # Take a window close to target_bytes but <= max_bytes
                low, high = 0, len(buf)
                # Binary search by bytes to find best cut <= max_bytes
                cut = min(len(buf), max(1, int(len(buf) * max_bytes / max(1, _utf8_len(buf)))))
                # Expand to word boundary if possible
                piece = buf[:cut]
                # Ensure piece fits by shrinking if needed
                while _utf8_len(piece) > max_bytes and cut > 1:
                    cut -= 1
                    piece = buf[:cut]
                # Try to not cut mid-word
                last_space = piece.rfind(" ")
                if last_space > 100:  # avoid creating 1-word pieces
                    piece = piece[:last_space]
                chunks.append(piece.strip())
                buf = buf[len(piece):].lstrip()
            if buf:
                current = [buf]
                current_bytes = _utf8_len(buf)
            continue
        # Normal packing
        if current_bytes + s_bytes + 1 <= max_bytes and current_bytes < target_bytes:
            current.append(s)
            current_bytes += s_bytes + 1
        else:
            if current:
                chunks.append(" ".join(current).strip())
            current = [s]
            current_bytes = s_bytes
    if current:
        chunks.append(" ".join(current).strip())

    # As a final guard, ensure all chunks <= max_bytes
    final: List[str] = []
    for c in chunks:
        if _utf8_len(c) <= max_bytes:
            final.append(c)
        else:
            # fallback hard split
            buf = c
            while _utf8_len(buf) > max_bytes:
                piece = buf[: max_bytes // 2]
                # expand piece by bytes up to max_bytes
                while _utf8_len(piece) < max_bytes and len(piece) < len(buf):
                    next_char = buf[len(piece)]
                    if _utf8_len(piece + next_char) > max_bytes:
                        break
                    piece += next_char
                final.append(piece.strip())
                buf = buf[len(piece):].lstrip()
            if buf:
                final.append(buf)
    return final


def main() -> None:
    if CHROMA_API_KEY is None:
        raise RuntimeError("CHROMA_API_KEY env var is required (check your .env)")
    if CHROMA_TENANT is None:
        raise RuntimeError("CHROMA_TENANT env var is required (set the tenant ID from Chroma Cloud)")
    if not INPUT_JSONL.exists():
        raise FileNotFoundError(f"Input JSONL not found: {INPUT_JSONL}")

    total = count_lines(INPUT_JSONL)
    print(f"Total records: {total}")

    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, trust_remote_code=True)

    print("Connecting to Chroma Cloud (CloudClient)...")
    client = chromadb.CloudClient(
        api_key=CHROMA_API_KEY,
        tenant=CHROMA_TENANT,
        database=CHROMA_DATABASE,
    )

    collection = client.get_or_create_collection(
        CHROMA_COLLECTION,
        metadata={"source": "Sahih Bukhari", "model": MODEL_NAME},
    )

    start = load_state()
    if start >= total:
        print("Nothing to upload. State indicates completion.")
        return

    with tqdm(total=total - start, desc="Uploading") as pbar:
        for batch_start_idx, batch in iter_jsonl_batches(INPUT_JSONL, start, BATCH_SIZE):
            # Expand batch into size-safe parts
            expanded_ids: List[str] = []
            expanded_metas: List[Dict[str, Any]] = []
            expanded_docs: List[str] = []

            for j, rec in enumerate(batch):
                meta = rec.get("metadata", {})
                parent_id = meta.get("hadith_id") or f"idx-{batch_start_idx + j}"
                text = rec.get("page_content", "")
                parts = chunk_text_by_bytes(text, MAX_DOC_BYTES, TARGET_CHUNK_BYTES)
                part_total = len(parts)
                for part_idx, part_text in enumerate(parts, start=1):
                    part_id = f"{parent_id}p{part_idx}"
                    # Compose metadata with part info
                    meta_with_parts = {**meta, "parent_hadith_id": parent_id, "part_index": part_idx, "part_total": part_total}
                    expanded_ids.append(part_id)
                    expanded_metas.append(meta_with_parts)
                    expanded_docs.append(part_text)

            # Send expanded data in sub-batches of BATCH_SIZE
            k = 0
            while k < len(expanded_docs):
                sub_ids = expanded_ids[k:k + BATCH_SIZE]
                sub_metas = expanded_metas[k:k + BATCH_SIZE]
                sub_docs = expanded_docs[k:k + BATCH_SIZE]

                embeddings = model.encode(
                    sub_docs,
                    batch_size=BATCH_SIZE,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                ).tolist()

                add_with_retries(collection, ids=sub_ids, embeddings=embeddings, metadatas=sub_metas, documents=sub_docs)

                k += len(sub_docs)

            # Advance state and progress bar by original records count
            next_index = batch_start_idx + len(batch)
            save_state(next_index)
            pbar.update(len(batch))

    print("Upload complete.")


if __name__ == "__main__":
    main()

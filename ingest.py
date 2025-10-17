 # Loads the Sahih Bukhari PDF, splits by hadith headers/separators, extracts metadata, and writes JSONL.
import re
import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import orjson
import pdfplumber
from langchain_core.documents import Document

WORKDIR = Path(__file__).parent
PDF_PATH = WORKDIR / "Sahih Bukhari.pdf"
OUTPUT_DIR = WORKDIR / "data"
OUTPUT_JSONL = OUTPUT_DIR / "hadiths.jsonl"
STATE_JSON = OUTPUT_DIR / "ingest_state.json"

HEADER_REGEX = re.compile(
    r"(?:^|\n)\s*(Volume\s+(?P<volume>\d+),\s*Book\s+(?P<book>\d+),\s*Number\s+(?P<number>\d+):\s*(?:Narrated\s+(?P<narrator>[^:\n]+):)?)",
    re.IGNORECASE,
)

SEPARATOR_REGEX = re.compile(r"\n[\-\u2014_]{5,}\s*\n")


def _clean_text(t: str) -> str:
    t = t.replace("\r", "")
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = "\n".join(line.rstrip() for line in t.splitlines())
    return t.strip()


def _extract_metadata(m: re.Match) -> Dict[str, Any]:
    volume = m.group("volume") if m.group("volume") else None
    book = m.group("book") if m.group("book") else None
    number = m.group("number") if m.group("number") else None
    narrator = m.group("narrator") if "narrator" in m.groupdict() else None

    def to_int(s: Any):
        try:
            return int(s) if s is not None else None
        except Exception:
            return None

    meta: Dict[str, Any] = {
        "volume": to_int(volume),
        "book": to_int(book),
        "number": to_int(number),
    }
    if narrator:
        meta["narrator"] = narrator.strip()
    if meta.get("volume") and meta.get("book") and meta.get("number"):
        meta["hadith_id"] = f"v{meta['volume']}-b{meta['book']}-n{meta['number']}"
    return meta


def _strip_header_from_text(raw: str) -> str:
    return HEADER_REGEX.sub("", raw, count=1).strip()


def _build_hadith_record(raw: str, header_match: re.Match) -> Dict[str, Any]:
    metadata = _extract_metadata(header_match)
    content = _strip_header_from_text(raw)
    content = _clean_text(content)
    title_parts = []
    if metadata.get("volume") is not None:
        title_parts.append(f"Volume {metadata['volume']}")
    if metadata.get("book") is not None:
        title_parts.append(f"Book {metadata['book']}")
    if metadata.get("number") is not None:
        title_parts.append(f"Number {metadata['number']}")
    title = ", ".join(title_parts)
    if metadata.get("narrator"):
        title += f": Narrated {metadata['narrator']}"

    page_content = _clean_text(content)
    return {
        "page_content": page_content,
        "metadata": {**metadata, "title": title},
    }


def _write_jsonl_append(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as f:
        f.write(orjson.dumps(record))
        f.write(b"\n")


def _load_state(state_path: Path) -> Dict[str, Any]:
    if not state_path.exists():
        return {"page": 1}
    try:
        data = state_path.read_bytes()
        return orjson.loads(data)
    except Exception:
        return {"page": 1}


def _save_state(state_path: Path, page: int) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state = {"page": page}
    state_path.write_bytes(orjson.dumps(state))


def _extract_text_from_page(page: pdfplumber.page.Page) -> str:
    # x_tolerance helps keep words in correct order; tweak if needed
    text = page.extract_text(x_tolerance=1.0) or ""
    return text


def process_pdf_stream(pdf_path: Path, out_jsonl: Path, state_path: Path) -> Tuple[int, int]:
    """Process PDF in a streaming manner.

    Returns: (num_pages_processed, num_hadiths_written)
    """
    state = _load_state(state_path)
    start_page = int(state.get("page", 1))

    buffer = ""  # carry-over across pages to catch headers spanning pages
    hadiths_written = 0
    pages_processed = 0

    with pdfplumber.open(str(pdf_path)) as pdf:
        total_pages = len(pdf.pages)
        for page_index in range(start_page - 1, total_pages):
            page = pdf.pages[page_index]
            text = _extract_text_from_page(page)
            if text:
                # Normalize page text
                text = text.replace("\r", "")
                buffer += ("\n" if buffer and not buffer.endswith("\n") else "") + text

            # Prefer header-based segmentation
            matches = list(HEADER_REGEX.finditer(buffer))
            if matches:
                for i, m in enumerate(matches):
                    start = m.start()
                    end = matches[i + 1].start() if i + 1 < len(matches) else None
                    if end is None:
                        # Keep the last segment (possibly incomplete) in buffer for next page
                        tail = buffer[start:]
                        buffer = tail
                        break
                    raw = buffer[start:end].strip()
                    record = _build_hadith_record(raw, m)
                    _write_jsonl_append(out_jsonl, record)
                    hadiths_written += 1
                else:
                    # If loop didn't break, it means last segment ended before end; clear buffer
                    buffer = buffer[matches[-1].start():]

            else:
                # Fallback: if no headers in buffer for a long time, try separator-based cuts
                # This keeps memory bounded even across many pages without headers
                sep_splits = re.split(SEPARATOR_REGEX, buffer)
                if len(sep_splits) > 1:
                    # For each complete segment (except last which may be incomplete), try header search
                    for chunk in sep_splits[:-1]:
                        chunk = chunk.strip()
                        if not chunk:
                            continue
                        m = HEADER_REGEX.search(chunk)
                        if not m:
                            continue
                        record = _build_hadith_record(chunk[m.start():], m)
                        _write_jsonl_append(out_jsonl, record)
                        hadiths_written += 1
                    buffer = sep_splits[-1]

            pages_processed += 1
            print(f"Processed page {page_index + 1} / {total_pages}")
            # Save state after each page so we can resume
            _save_state(state_path, page_index + 2)

        # End of document: flush any remaining complete hadith
        matches = list(HEADER_REGEX.finditer(buffer))
        if matches:
            for i, m in enumerate(matches):
                start = m.start()
                end = matches[i + 1].start() if i + 1 < len(matches) else len(buffer)
                raw = buffer[start:end].strip()
                if not raw:
                    continue
                record = _build_hadith_record(raw, m)
                _write_jsonl_append(out_jsonl, record)
                hadiths_written += 1
        else:
            # As a last resort, separator-only at EOF
            chunks = re.split(SEPARATOR_REGEX, buffer)
            for chunk in chunks:
                chunk = chunk.strip()
                if not chunk:
                    continue
                m = HEADER_REGEX.search(chunk)
                if not m:
                    continue
                record = _build_hadith_record(chunk[m.start():], m)
                _write_jsonl_append(out_jsonl, record)
                hadiths_written += 1

        # Save final state beyond last page
        _save_state(state_path, len(pdf.pages) + 1)

    return pages_processed, hadiths_written


def build_documents_from_jsonl(path: Path) -> List[Document]:
    docs: List[Document] = []
    if not path.exists():
        return docs
    with path.open("rb") as f:
        for line in f:
            if not line.strip():
                continue
            obj = orjson.loads(line)
            docs.append(Document(page_content=obj["page_content"], metadata=obj["metadata"]))
    return docs


def main() -> None:
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found at {PDF_PATH}")

    # If output exists, we continue appending (resume-friendly)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Streaming PDF and writing hadiths...")
    pages_processed, hadiths_written = process_pdf_stream(PDF_PATH, OUTPUT_JSONL, STATE_JSON)
    print(f"Pages processed in this run: {pages_processed}")
    print(f"Hadiths written in this run: {hadiths_written}")

    # Load first few for quick verification
    docs = build_documents_from_jsonl(OUTPUT_JSONL)
    for i, doc in enumerate(docs[:3]):
        meta = doc.metadata
        print("- Sample", i + 1, meta.get("hadith_id"), meta.get("title"))
        text = doc.page_content
        print(text[:300].replace("\n", " ") + ("..." if len(text) > 300 else ""))
        print()

    print(f"Saved/updated JSONL at: {OUTPUT_JSONL}")
    print(f"Resume state at: {STATE_JSON}")


if __name__ == "__main__":
    main()

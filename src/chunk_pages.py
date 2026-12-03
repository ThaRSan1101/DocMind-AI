
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "data" / "processed" / "pages.json"
OUTPUT_FILE = ROOT / "data" / "processed" / "chunks.json"

_HEADING_LINE_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+)?[A-Z0-9][^\n]{1,80}$")


def _looks_like_heading(line, prev_line=""):
    """Heuristic for standalone section/project headings in pypdf text."""
    stripped = line.strip()
    if not stripped:
        return False
    words = stripped.split()
    if not 1 <= len(words) <= 9:
        return False
    if stripped.endswith((",", ";", ":", "?", "!")):
        return False
    if stripped.endswith(".") and not re.match(r"^\d+(?:\.\d+)*\.", stripped):
        return False
    if not _HEADING_LINE_RE.match(stripped):
        return False
    prev = prev_line.strip()
    if prev and not prev.endswith((".", "!", "?", ":")) and len(prev.split()) < 4:
        return False
    return True


def _split_sections(text, min_section_words=35):
    """Split text into logical sections at blank lines or standalone headings."""
    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n+", text.strip()) if b.strip()]
    if not raw_blocks:
        return []

    sections = []
    for block in raw_blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) <= 1:
            sections.append(block)
            continue

        current_lines = []
        current_words = 0
        for idx, line in enumerate(lines):
            prev_line = lines[idx - 1] if idx > 0 else ""
            if (
                current_lines
                and current_words >= min_section_words
                and _looks_like_heading(line, prev_line)
            ):
                sections.append("\n".join(current_lines))
                current_lines = [line]
                current_words = len(line.split())
            else:
                current_lines.append(line)
                current_words += len(line.split())

        if current_lines:
            sections.append("\n".join(current_lines))

    # Merge tiny trailing/leading fragments (e.g. a lone heading block) with neighbors.
    merged = []
    for sec in sections:
        if merged and len(merged[-1].split()) < min_section_words:
            merged[-1] = merged[-1] + "\n" + sec
        else:
            merged.append(sec)
    if len(merged) > 1 and len(merged[-1].split()) < min_section_words:
        merged[-2] = merged[-2] + "\n" + merged[-1]
        merged.pop()
    return merged


def _slide_window_words(words, chunk_size, overlap):
    """Split a word list into overlapping windows, preferring sentence boundaries."""
    chunks = []
    start = 0
    total = len(words)
    min_cut = max(1, chunk_size // 2)

    while start < total:
        end = min(start + chunk_size, total)
        if end < total:
            # Prefer ending at the latest sentence boundary in the second half of the window.
            for idx in range(end - 1, start + min_cut - 1, -1):
                if words[idx].endswith((".", "!", "?")):
                    end = idx + 1
                    break

        chunks.append(" ".join(words[start:end]))
        if end >= total:
            break

        next_start = max(start + 1, end - overlap)
        start = next_start

    return chunks


def chunk_text(text, chunk_size=150, overlap=30):
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    if not text or not text.strip():
        return []

    sections = _split_sections(text)
    if not sections:
        return []

    # Combine consecutive small sections only when their total stays within chunk_size
    # AND neither starts a distinct large section.
    chunks = []
    for section in sections:
        words = section.split()
        if not words:
            continue
        if len(words) <= chunk_size:
            chunks.append(" ".join(words))
        else:
            chunks.extend(_slide_window_words(words, chunk_size, overlap))

    return chunks


def main():
    if not INPUT_FILE.exists():
        print("pages.json not found. Run prepare_pages.py first.")
        return

    pages = json.loads(INPUT_FILE.read_text(encoding="utf-8"))

    all_chunks = []

    for page_data in pages:
        text = page_data["text"]

        chunks = chunk_text(text)

        for index, chunk in enumerate(chunks, start=1):
            chunk_data = {
                "chunk_id": f"{page_data['source']}:p{page_data['page']}:c{index}",
                "source": page_data["source"],
                "page": page_data["page"],
                "chunk_index": index,
                "text": chunk,
                "word_count": len(chunk.split())
            }

            all_chunks.append(chunk_data)

    OUTPUT_FILE.write_text(
        json.dumps(all_chunks, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"Total pages: {len(pages)}")
    print(f"Total chunks: {len(all_chunks)}")

    if all_chunks:
        print("\nFirst chunk preview:")
        print(all_chunks[0]["text"][:300])


if __name__ == "__main__":
    main()

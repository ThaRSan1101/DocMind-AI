
import json
from pathlib import Path
from pypdf import PdfReader

# Project paths
ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "data" / "pdfs"
OUTPUT_FILE = ROOT / "data" / "processed" / "pages.json"

pages = []

# Process all PDF files
for pdf_path in sorted(PDF_DIR.glob("*.pdf")):

    reader = PdfReader(pdf_path)

    print(f"Processing: {pdf_path.name}")

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""
        text = text.strip()

        if not text:
            print(f"Page {page_number}: No extractable text")
            continue

        page_data = {
            "source": pdf_path.name,
            "page": page_number,
            "text": text
        }

        pages.append(page_data)

        print(f"Page {page_number}: Extracted")

# Save structured data
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE.write_text(
    json.dumps(pages, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print(f"Total pages saved: {len(pages)}")
print(f"Output: {OUTPUT_FILE}")

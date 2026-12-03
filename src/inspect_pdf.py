
from pypdf import PdfReader

reader = PdfReader("data/pdfs/sample.pdf")

print("Total pages:", len(reader.pages))

for page_number, page in enumerate(reader.pages, start=1):

    print(f"\n---------- PAGE {page_number} ----------")

    text = page.extract_text()

    print(text)

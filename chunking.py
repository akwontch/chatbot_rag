from pypdf import PdfReader

def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def chunk_text(text, size=100, overlap=20):
    words = text.split()
    chunks = []

    for i in range(0, len(words), size - overlap):
        chunk = " ".join(words[i:i+size])
        chunks.append(chunk)

    return chunks

# Charger PDF
text = extract_text("data/savoirs.pdf")

# Faire les chunks
chunks = chunk_text(text)

# Affichage
for i, chunk in enumerate(chunks[:5]):
    print(f"\n--- Chunk {i+1} ---\n")
    print(chunk)
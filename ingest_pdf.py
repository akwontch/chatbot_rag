import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb

DATA_PATH = "data/"

# ✅ Modèle embedding
model = SentenceTransformer('all-MiniLM-L6-v2')

# ✅ Client persistant CORRECT
client = chromadb.PersistentClient(
    path=r"C:\Users\INFOGENIE\chatbot_rag\db"
)

# ✅ Collection avec cosine
collection = client.get_or_create_collection(
    name="rag_collection",
    metadata={"hnsw:space": "cosine"}
)

# ✅ On évite double ingestion
if collection.count() > 0:
    print("⚠️ Base déjà remplie — ingestion ignorée")
    print("Nombre de documents :", collection.count())
    exit()

# --------- FONCTIONS ---------
def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        content = page.extract_text()
        if content:
            text += content
    return text


def chunk_text(text, size=100, overlap=30):
    words = text.split()
    chunks = []

    for i in range(0, len(words), size - overlap):
        chunk = " ".join(words[i:i+size])
        chunks.append(chunk)

    return chunks


# --------- INGESTION ---------
doc_id = 0

for file in os.listdir(DATA_PATH):
    if file.endswith(".pdf"):
        print(f"📄 Traitement : {file}")

        text = extract_text(os.path.join(DATA_PATH, file))
        chunks = chunk_text(text)

        for chunk in chunks:
            if chunk.strip():
                embedding = model.encode(chunk).tolist()

                collection.add(
                    documents=[chunk],
                    embeddings=[embedding],
                    ids=[str(doc_id)]
                )

                doc_id += 1

print("✅ Ingestion terminée")
print("Nombre de documents :", collection.count())
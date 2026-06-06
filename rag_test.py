import os
from dotenv import load_dotenv
from google import genai
import chromadb
from sentence_transformers import SentenceTransformer

# Charger la clé API
load_dotenv()

# Initialiser Gemini
client_gemini = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

# Initialiser modèle embedding
model = SentenceTransformer('all-MiniLM-L6-v2')

# Initialiser Chroma
client_db = chromadb.Client()
collection = client_db.create_collection("rag_collection")

# ---- DATA (exemple, remplaçable plus tard par tes PDF) ----
chunks = [
    "Les pratiques spirituelles africaines incluent des rituels ancestraux.",
    "Les savoirs spirituels sont transmis de génération en génération.",
    "Les pratiques spirituelles incluent la méditation et les invocations."
]

# Ajouter les chunks à la base
for i, chunk in enumerate(chunks):
    embedding = model.encode(chunk).tolist()
    collection.add(
        documents=[chunk],
        embeddings=[embedding],
        ids=[str(i)]
    )

# ---- QUESTION UTILISATEUR ----
question = "Quelles pratiques spirituelles africaines existent ?"

# Transformer question en embedding
query_embedding = model.encode(question).tolist()

# Recherche
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=2
)

context = " ".join(results["documents"][0])

# ---- PROMPT sécurisé ----
prompt = f"""
Tu es un expert en spiritualité africaine.

Réponds uniquement à partir du contexte ci-dessous.
Si la réponse n’y est pas, dis exactement :
"Je ne sais pas d'après mes sources."

Réponds de façon claire et concise.

Contexte :
{context}

Question :
{question}

Réponse :
"""

# Appeler Gemini
response = client_gemini.models.generate_content(
    model="models/gemini-3.5-flash",
    contents=prompt
)

print("\n🤖 Réponse du chatbot :\n")
print(response.text)
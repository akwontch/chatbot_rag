import os
import chainlit as cl
from dotenv import load_dotenv
from google import genai
import chromadb
from sentence_transformers import SentenceTransformer

load_dotenv()

# ✅ Gemini
client_gemini = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

# ✅ Chroma DB
client_db = chromadb.PersistentClient(
    path=r"C:\Users\INFOGENIE\chatbot_rag\db"
)

collection = client_db.get_or_create_collection(
    name="rag_collection",
    metadata={"hnsw:space": "cosine"}
)

# ✅ Chargement modèle
@cl.on_chat_start
async def init():
    global model
    
    
# ✅ message utilisateur
    await cl.Message(
        content="""👋 Bonjour !

Je suis votre assistant basé sur vos documents 📄.

👉 Posez-moi une question en lien avec vos fichiers.

✅ Je répondrai uniquement à partir de mes sources.
"""
    ).send()

    print("🔄 Chargement du modèle embedding...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("✅ Système prêt")


# ✅ Fonction RAG
def run_rag(question):
    query_embedding = model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=6
    )

    docs = results.get("documents", [])

    if not docs or not docs[0]:
        context = ""
        sources = []
    else:
        chunks = docs[0]
        context = " ".join(chunks)
        sources = chunks[:2]

    print("\n==== CONTEXT ====\n")
    print(context[:500])

    prompt = f"""

Tu es un assistant expert.

Réponds à la question uniquement en utilisant les informations du contexte.

Règles :
- Si la réponse est dans le contexte, réponds clairement et précisément.
- Structure ta réponse en phrases complètes et bien organisées.
- Si possible, explique en plusieurs points ou paragraphes.
- N'invente jamais d'information.
- Si l'information n'est pas présente, dis :
  "Je ne sais pas d'après mes sources."


Contexte :
{context}

Question :
{question}

Réponse détaillée, claire, structurée (avec paragraphes si nécessaire) :
"""

    # ✅ bloc try/except CORRECT
    try:
        response = client_gemini.models.generate_content(
            model="models/gemini-3.5-flash",
            contents=prompt
        )
        answer = response.text

    except Exception as e:
        print("ERREUR GEMINI :", e)
        answer = "⚠️ Le service est temporairement indisponible (quota atteint ou surcharge). Réessaie dans quelques instants."

    # ✅ afficher sources seulement si réponse valide
    if (
        sources
        and "je ne sais pas" not in answer.lower()
        and "indisponible" not in answer.lower()
    ):
        answer += "\n\n📚 Sources utilisées :\n"
        for s in sources:
            clean_source = s.strip().replace("\n", " ")
            answer += f"• {clean_source[:300]}...\n"

    return answer


# ✅ Chat
@cl.on_message
async def main(message: cl.Message):   
    msg = cl.Message(content="🤔 Réflexion en cours...")
    await msg.send()

    answer = run_rag(message.content)

    msg.content = answer
    await msg.update()

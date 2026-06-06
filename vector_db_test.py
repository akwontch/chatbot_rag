import chromadb
from sentence_transformers import SentenceTransformer

# Initialiser modèle embedding
model = SentenceTransformer('all-MiniLM-L6-v2')

# Créer base vectorielle
client = chromadb.Client()
collection = client.create_collection("test_collection")

# Tes chunks (exemple)
chunks = [
    "Les pratiques spirituelles africaines incluent des rituels ancestraux.",
    "Les savoirs spirituels sont transmis de génération en génération.",
    "Les voitures électriques deviennent populaires en Europe."
]

# Ajouter dans la base
for i, chunk in enumerate(chunks):
    embedding = model.encode(chunk).tolist()
    collection.add(
        documents=[chunk],
        embeddings=[embedding],
        ids=[str(i)]
    )

print("✅ Chunks ajoutés à la base")

# Tester une recherche
query = "Qu'est-ce qu'un rituel africain ?"
query_embedding = model.encode(query).tolist()

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=2
)

print("\n🔍 Résultats de la recherche :\n")

for result in results['documents'][0]:
    print("-", result)
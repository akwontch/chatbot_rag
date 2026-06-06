from sentence_transformers import SentenceTransformer

# Charger modèle d'embedding
model = SentenceTransformer('all-MiniLM-L6-v2')

# Exemple de textes
texts = [
    "rituel spirituel africain",
    "pratique spirituelle en Afrique",
    "voiture rouge rapide"
]

# Transformer en vecteurs
embeddings = model.encode(texts)

# Afficher résultats
for text, emb in zip(texts, embeddings):
    print(f"\nTexte : {text}")
    print(f"Embedding (5 premières valeurs) : {emb[:5]}")
    
from sklearn.metrics.pairwise import cosine_similarity

# Calcul similarité
sim = cosine_similarity([embeddings[0]], [embeddings[1]])
print("\nSimilarité entre texte 1 et 2 :", sim)

sim2 = cosine_similarity([embeddings[0]], [embeddings[2]])
print("Similarité entre texte 1 et 3 :", sim2)
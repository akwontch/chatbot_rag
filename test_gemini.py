import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

question = "Quel est le nom d'un prénom d'un Dieu inexistant ?"

prompt = f"""
Tu es un expert en spiritualité africaine.

Réponds uniquement si l'information est certaine et claire.
Sinon dis exactement : "Je ne sais pas."

Fais une réponse courte et précise.

Question : {question}
"""

response = client.models.generate_content(
    model="models/gemini-3.5-flash",
    contents=prompt
)

print(response.text)
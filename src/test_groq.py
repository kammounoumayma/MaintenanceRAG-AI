import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODEL_NAME = os.getenv("GROQ_MODEL")

response = client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {
            "role": "user",
            "content": "Explique le RAG en une phrase en français."
        }
    ]
)

print("=" * 60)
print("MAINTENANCERAG AI - LLM TEST")
print("=" * 60)

print("Modele :", MODEL_NAME)
print("Connexion Groq reussie")
print("Reponse :", response.choices[0].message.content)
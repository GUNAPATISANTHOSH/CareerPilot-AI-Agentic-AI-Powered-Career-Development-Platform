from google import genai
from dotenv import load_dotenv
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

model = os.getenv("GEMINI_MODEL")

print("Testing Gemini connection...")

try:
    response = client.models.generate_content(
        model=model,
        contents="Explain Python in two sentences."
    )

    print("Gemini is working!")
    print(response.text)

except Exception as e:
    print("Gemini error:", repr(e))
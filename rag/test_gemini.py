import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL_NAME = "gemini-3-flash-preview"

try:

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents="Say hello in one sentence."
    )

    print("\nGemini Response:")
    print(response.text)

except Exception as e:

    print("\nGemini API Error:")
    print(e)

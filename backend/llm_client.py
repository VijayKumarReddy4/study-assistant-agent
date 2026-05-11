from google import genai
from google.genai import types

from .config import GOOGLE_API_KEY, GEMINI_MODEL_NAME

if not GOOGLE_API_KEY:
    raise RuntimeError(
        "GOOGLE_API_KEY is not set. "
        "Get a free key at https://aistudio.google.com/app/apikey "
        "and add GOOGLE_API_KEY=... to your .env file."
    )

_client = genai.Client(api_key=GOOGLE_API_KEY)

_SYSTEM_INSTRUCTION = "You are a helpful teaching assistant for university students."


def call_llm(prompt: str) -> str:
    """
    Call Gemini with a plain-text prompt and return the response text.
    """
    response = _client.models.generate_content(
        model=GEMINI_MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM_INSTRUCTION,
            temperature=0.3,
        ),
    )
    return response.text.strip()
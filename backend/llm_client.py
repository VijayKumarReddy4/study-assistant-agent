from openai import OpenAI
from .config import OPENAI_API_KEY, OPENAI_MODEL_NAME

if not OPENAI_API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY is not set. "
        "Create a .env file in the project root with OPENAI_API_KEY=..."
    )

client = OpenAI(api_key=OPENAI_API_KEY)


def call_llm(prompt: str) -> str:
    """
    Call the LLM with a plain-text prompt and return the response text.
    """
    response = client.chat.completions.create(
        model=OPENAI_MODEL_NAME,
        temperature=0.3,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful teaching assistant for university students.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content.strip()

from typing import Any, Dict, List, Tuple, Optional

from .retrieval import retrieve_relevant_chunks
from .llm_client import call_llm


def _build_context_snippet(chunks: List[Tuple[str, str]]) -> str:
    parts = []
    for text, source in chunks:
        parts.append(f"Source: {source}\n{text}")
    return "\n\n".join(parts)


def _generate_explanation(question: str, context: str) -> str:
    prompt = f"""
You are a teaching assistant for a university course.

Student question:
{question}

Relevant excerpts from the official course notes/slides:
{context}

Task:
1. Explain the concept in clear, simple language.
2. Use headings and bullet points where helpful.
3. If the notes do not contain enough information, mention that limitation.
"""
    return call_llm(prompt)


def _generate_practice_questions(question: str, explanation: str, context: str) -> str:
    prompt = f"""
You are a teaching assistant.

The student asked:
{question}

You previously gave this explanation:
{explanation}

Notes/slides context:
{context}

Create 5 practice questions:
- 2 conceptual short-answer questions
- 2 applied scenario/example questions
- 1 multiple-choice question with 4 options (A–D)

Then provide an answer key.
Label sections clearly as 'Questions' and 'Answers'.
"""
    return call_llm(prompt)


def run_agent(
    question: str,
    extra_text: Optional[str] = None,
    extra_source: str = "Uploaded file",
) -> Dict[str, Any]:
    """
    Multi-step workflow:
    1) Retrieve relevant note chunks from the pre-indexed notes.
    2) Optionally append text from an uploaded file as an additional source.
    3) Generate explanation.
    4) Generate practice questions + answers.
    """
    # Step 1: retrieve from indexed notes
    chunks = retrieve_relevant_chunks(question, top_k=5)

    # Step 1b: optionally add uploaded file as extra source
    if extra_text:
        chunks.append((extra_text, extra_source))

    # Step 2: build context
    context = _build_context_snippet(chunks)

    # Step 3: explanation
    explanation = _generate_explanation(question, context)

    # Step 4: practice questions
    practice = _generate_practice_questions(question, explanation, context)

    return {
        "question": question,
        "sources": chunks,
        "explanation": explanation,
        "practice": practice,
    }

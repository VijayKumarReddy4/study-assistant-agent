import os
import sys

import streamlit as st
from pypdf import PdfReader  # for reading uploaded PDFs

# Make "backend" package importable when running `streamlit run frontend/app.py`
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from backend.agent import run_agent  # type: ignore

def read_uploaded_file(uploaded_file) -> str:
    """
    Read the contents of an uploaded .txt or .pdf file into a text string.
    """
    if uploaded_file is None:
        return ""

    name = uploaded_file.name.lower()

    if name.endswith(".txt"):
        # UploadedFile.read() returns bytes
        return uploaded_file.read().decode("utf-8", errors="ignore")

    if name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)

    # Unsupported type; just return empty
    return ""

def main() -> None:
    st.set_page_config(page_title="Study Assistant Agent", layout="wide")

    st.title("Study Assistant – Multi-step Agent")
    st.write(
        "Ask a question about your course notes. "
        "The agent will find relevant material, explain the concept, "
        "and generate practice questions automatically."
    )

    question = st.text_area("Enter your question:", height=150)

    uploaded_file = st.file_uploader(
        "Optional: upload an additional .txt or .pdf file with notes",
        type=["txt", "pdf"],
    )

    if st.button("Run Agent"):
        q = question.strip()
        if not q:
            st.warning("Please enter a question first.")
            return

        extra_text = read_uploaded_file(uploaded_file)
        extra_source = uploaded_file.name if uploaded_file else "Uploaded file"

        with st.spinner("Running agent pipeline..."):
            result = run_agent(q, extra_text=extra_text or None, extra_source=extra_source)

        st.subheader("Relevant Sources from Notes")
        for text, source in result["sources"]:
            with st.expander(source):
                st.write(text)

        st.subheader("Explanation")
        st.write(result["explanation"])

        st.subheader("Practice Questions + Answers")
        st.write(result["practice"])


if __name__ == "__main__":
    main()

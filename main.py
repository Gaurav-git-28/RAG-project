import os
import sys

import rag

DEFAULT_PDF = "document_loaders/adobe.pdf"


def main():
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PDF
    if not os.path.isfile(pdf_path):
        sys.exit(f"File not found: {pdf_path}")
    if not rag.has_api_key():
        sys.exit("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")

    print(f"Loading {pdf_path}...")
    try:
        store = rag.load_or_create_index(pdf_path, rag.get_embeddings())
    except Exception as e:
        sys.exit(f"Could not index the PDF: {e}")
    llm = rag.get_llm()
    history = []

    print("\nRAG System Ready! Press 0 to exit.")
    while True:
        try:
            query = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query == "0":
            break
        if not query:
            continue

        try:
            text, docs = rag.answer(store, llm, query, history)
        except Exception as e:
            print(f"\nError: {e}")
            continue

        pages = sorted({rag.page_number(d) for d in docs})
        print(f"\nAI: {text}")
        print(f"(retrieved from pages: {', '.join(map(str, pages))})")
        history += [{"role": "user", "content": query}, {"role": "assistant", "content": text}]


if __name__ == "__main__":
    main()

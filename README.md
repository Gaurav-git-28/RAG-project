# RAG Book Assistant

Upload a PDF and ask questions about it. Answers come only from the text of the document, and the app shows which passages it used. If the answer isn't in the PDF, it says so.

Built with LangChain, ChromaDB, Google Gemini and Streamlit.

## How it works

1. The PDF is split into chunks of 1000 characters with a 100 character overlap.
2. Each chunk is embedded with `gemini-embedding-001` and stored in a local Chroma database.
3. For each question, MMR search picks 4 chunks that are relevant but not near-duplicates of each other.
4. Gemini answers using only those chunks. Follow-up questions are first rewritten using the chat history, so "why is that?" works.

Each PDF gets its own index in `chroma_dbs/`, so opening the same file again doesn't re-embed it.

## Setup

You need Python 3.11 and a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

```powershell
git clone https://github.com/Gaurav-git-28/RAG-project.git
cd RAG-project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

On Mac or Linux, use `source .venv/bin/activate` and `cp` instead.

Then put your key in `.env`.

## Usage

Web app:

```
streamlit run app.py
```

Terminal:

```
python main.py path/to/file.pdf
```

Without a path it uses the sample PDF in `document_loaders/`.

To index a PDF without starting a chat:

```
python create_database.py path/to/file.pdf
```

## Files

- `rag.py` - loading, indexing, retrieval and answering
- `app.py` - Streamlit app
- `main.py` - terminal chat
- `tests/` - run with `pytest`, no API key needed

The other folders are small scripts I used to try out LangChain features. Run them from the project root, e.g. `python retrievers/mmr.py`.

- `document_loaders/` - loading PDFs, text files and web pages
- `retrievers/` - MMR vs similarity search, multi-query, arXiv
- `vector_store/` - Chroma basics

## Limitations

- Scanned PDFs don't work because there is no OCR.
- Text sent for embedding and answering goes to the Gemini API, so don't use it with confidential documents.

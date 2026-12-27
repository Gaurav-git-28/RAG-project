import hashlib
import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DB_ROOT = "chroma_dbs"
EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful AI assistant.
Use only the provided context to answer the question.
If the answer is not present in the context, say: "I could not find the answer in the document."
"""),
    ("human", """Context:
{context}

Question: {question}""")
])

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Rewrite the user's last question so it makes sense without the chat history.
Do not answer it. If it is already clear on its own, return it unchanged."""),
    ("human", """Chat history:
{history}

Last question: {question}""")
])


def has_api_key():
    return bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))


def get_embeddings():
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, client_args={"http2": False})


def get_llm():
    return ChatGoogleGenerativeAI(model=CHAT_MODEL, client_args={"http2": False})


def index_dir(pdf_path, name=None):
    """Folder for this PDF's index. The hash keeps two files with the same name apart."""
    name = name or os.path.basename(pdf_path)
    with open(pdf_path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()[:10]
    stem = os.path.splitext(name)[0]
    safe_name = "".join(c if c.isascii() and c.isalnum() else "_" for c in stem)[:40]
    return os.path.join(DB_ROOT, f"{safe_name}_{digest}")


def split_pdf(pdf_path):
    docs = PyPDFLoader(pdf_path).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
    if not chunks:
        raise ValueError("No text found in this PDF. Scanned PDFs need OCR first.")
    return chunks


def load_or_create_index(pdf_path, embeddings, name=None):
    store = Chroma(
        persist_directory=index_dir(pdf_path, name),
        embedding_function=embeddings
    )
    # Checking for stored chunks, not just the folder: a failed run leaves an empty one
    if not store.get(limit=1)["ids"]:
        store.add_documents(split_pdf(pdf_path))
    return store


def retrieve(store, question):
    retriever = store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5}
    )
    return retriever.invoke(question)


def page_number(doc):
    # PyPDFLoader counts pages from 0
    page = doc.metadata.get("page")
    return page + 1 if page is not None else "N/A"


def answer(store, llm, question, history=()):
    """Return (answer text, chunks used). history is a list of {"role", "content"} dicts."""
    if history:
        recent = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
        rewritten = llm.invoke(REWRITE_PROMPT.invoke({"history": recent, "question": question}))
        question = rewritten.text.strip() or question

    docs = retrieve(store, question)
    context = "\n\n".join(doc.page_content for doc in docs)
    response = llm.invoke(ANSWER_PROMPT.invoke({"context": context, "question": question}))
    return response.text, docs

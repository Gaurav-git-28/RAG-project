import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from pypdf import PdfWriter

import rag

SAMPLE_PDF = "document_loaders/adobe.pdf"


class FakeLLM:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt.to_string())
        return AIMessage(content=self.replies.pop(0))


@pytest.fixture
def embeddings(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "DB_ROOT", str(tmp_path / "db"))
    return DeterministicFakeEmbedding(size=32)


def test_same_name_different_content_gets_separate_index(tmp_path):
    a, b = tmp_path / "a.pdf", tmp_path / "b.pdf"
    a.write_bytes(b"one")
    b.write_bytes(b"two")
    assert rag.index_dir(a, "book.pdf") != rag.index_dir(b, "book.pdf")


def test_index_is_reused(embeddings, monkeypatch):
    first = rag.load_or_create_index(SAMPLE_PDF, embeddings)
    count = len(first.get()["ids"])
    monkeypatch.setattr(rag, "split_pdf", lambda path: pytest.fail("indexed twice"))
    second = rag.load_or_create_index(SAMPLE_PDF, embeddings)
    assert len(second.get()["ids"]) == count > 0


def test_failed_indexing_can_be_retried(embeddings, monkeypatch):
    def fail(texts):
        raise RuntimeError("quota exceeded")

    with monkeypatch.context() as m:
        m.setattr(DeterministicFakeEmbedding, "embed_documents", lambda self, texts: fail(texts))
        with pytest.raises(RuntimeError):
            rag.load_or_create_index(SAMPLE_PDF, embeddings)
    assert rag.load_or_create_index(SAMPLE_PDF, embeddings).get()["ids"]


def test_pdf_without_text_is_rejected(tmp_path):
    path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(path)
    with pytest.raises(ValueError, match="No text found"):
        rag.split_pdf(str(path))


def test_page_number_starts_at_one():
    assert rag.page_number(Document(page_content="x", metadata={"page": 0})) == 1
    assert rag.page_number(Document(page_content="x")) == "N/A"


def test_answer_uses_retrieved_context(embeddings):
    store = rag.load_or_create_index(SAMPLE_PDF, embeddings)
    llm = FakeLLM("done")
    text, docs = rag.answer(store, llm, "What is this?")
    assert text == "done"
    assert len(docs) == 4
    assert docs[0].page_content in llm.prompts[0]


def test_follow_up_question_is_rewritten(embeddings):
    store = rag.load_or_create_index(SAMPLE_PDF, embeddings)
    llm = FakeLLM("What is the Docker time limit?", "10 seconds")
    history = [{"role": "user", "content": "Tell me about Docker"}]
    rag.answer(store, llm, "What is its time limit?", history)
    assert "What is the Docker time limit?" in llm.prompts[1]

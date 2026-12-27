"""Index a PDF ahead of time: python create_database.py path/to/file.pdf"""
import sys

import rag

pdf_path = sys.argv[1] if len(sys.argv) > 1 else "document_loaders/adobe.pdf"
rag.load_or_create_index(pdf_path, rag.get_embeddings())
print(f"Index ready in {rag.index_dir(pdf_path)}")

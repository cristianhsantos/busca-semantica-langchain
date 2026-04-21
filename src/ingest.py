import os
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

from providers import get_embeddings

load_dotenv()


def ingest_pdf() -> None:
    pdf_path = os.getenv("PDF_PATH", "document.pdf")
    database_url = os.getenv("DATABASE_URL")
    collection_name = os.getenv("PG_VECTOR_COLLECTION_NAME")

    if not database_url:
        raise RuntimeError("DATABASE_URL não definida no .env")
    if not collection_name:
        raise RuntimeError("PG_VECTOR_COLLECTION_NAME não definida no .env")

    resolved_pdf = Path(pdf_path)
    if not resolved_pdf.is_absolute():
        resolved_pdf = Path(__file__).resolve().parent.parent / pdf_path
    if not resolved_pdf.exists():
        raise FileNotFoundError(f"PDF não encontrado: {resolved_pdf}")

    print(f"Carregando PDF: {resolved_pdf}")
    docs = PyPDFLoader(str(resolved_pdf)).load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        add_start_index=False,
    )
    chunks = splitter.split_documents(docs)
    print(f"Gerados {len(chunks)} chunks. Calculando embeddings...")

    store = PGVector(
        embeddings=get_embeddings(),
        collection_name=collection_name,
        connection=database_url,
        use_jsonb=True,
    )
    ids = [str(uuid4()) for _ in chunks]
    store.add_documents(documents=chunks, ids=ids)

    print(f"Ingestão concluída: {len(chunks)} chunks gravados na coleção '{collection_name}'.")


if __name__ == "__main__":
    ingest_pdf()

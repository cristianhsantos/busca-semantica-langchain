import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_postgres import PGVector

from providers import get_embeddings, get_llm

load_dotenv()


PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
""".strip()


_store = None
_llm = None
_prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)


def _get_store() -> PGVector:
    global _store
    if _store is None:
        database_url = os.getenv("DATABASE_URL")
        collection_name = os.getenv("PG_VECTOR_COLLECTION_NAME")
        if not database_url:
            raise RuntimeError("DATABASE_URL não definida no .env")
        if not collection_name:
            raise RuntimeError("PG_VECTOR_COLLECTION_NAME não definida no .env")
        _store = PGVector(
            embeddings=get_embeddings(),
            collection_name=collection_name,
            connection=database_url,
            use_jsonb=True,
        )
    return _store


def _get_llm():
    global _llm
    if _llm is None:
        _llm = get_llm()
    return _llm


def search_prompt(question: str) -> str:
    if not question or not question.strip():
        return "Não tenho informações necessárias para responder sua pergunta."

    store = _get_store()
    results = store.similarity_search_with_score(question, k=10)

    contexto = "\n\n".join(doc.page_content for doc, _score in results).strip()
    if not contexto:
        return "Não tenho informações necessárias para responder sua pergunta."

    prompt_text = _prompt.format(contexto=contexto, pergunta=question)
    response = _get_llm().invoke(prompt_text)
    return getattr(response, "content", str(response)).strip()

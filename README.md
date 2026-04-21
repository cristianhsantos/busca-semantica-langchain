# Desafio MBA — Ingestão e Busca Semântica com LangChain + pgVector

RAG mínimo em Python que:

1. Lê um PDF (`document.pdf`), divide em chunks e grava os embeddings num Postgres com extensão `pgvector`.
2. Expõe um chat CLI que responde perguntas usando **apenas** o conteúdo do PDF.

Suporta **OpenAI** e **Gemini** como provedor de embeddings e LLM, selecionável via variável de ambiente `PROVIDER`.

---

## Pré-requisitos

- Python 3.11+
- Docker + Docker Compose
- Uma chave de API:
  - OpenAI (`OPENAI_API_KEY`) **ou**
  - Google Gemini (`GOOGLE_API_KEY`)

---

## Instalação

```bash
# 1. Ambiente virtual
python -m venv venv
source venv/bin/activate            # Linux / macOS
# source venv/Scripts/activate      # Windows Git Bash
# .\venv\Scripts\activate           # Windows PowerShell

# 2. Dependências
pip install --upgrade pip
pip install -r requirements.txt

# 3. Variáveis de ambiente
cp .env.example .env
# edite .env e preencha as chaves de API
```

No `.env` configure:

- `PROVIDER=openai` (default) ou `PROVIDER=gemini`
- `OPENAI_API_KEY=...` **ou** `GOOGLE_API_KEY=...` (de acordo com o provedor escolhido)
- `DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/rag` (já configurado)
- `PG_VECTOR_COLLECTION_NAME=pdf_documents` (já configurado)
- `PDF_PATH=document.pdf` (já configurado)

---

## Execução

### 1. Subir o banco de dados

```bash
docker compose up -d
```

Isso inicia o Postgres em `localhost:5432` e cria a extensão `vector` automaticamente.

### 2. Ingerir o PDF

```bash
python src/ingest.py
```

Saída esperada: número de chunks gerados e gravados na coleção `pdf_documents`.

### 3. Chat CLI

```bash
python src/chat.py
```

Exemplo:

```
PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: O faturamento foi de 10 milhões de reais.

PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
```

Digite `sair`, `exit`, `quit` ou `Ctrl+C` para encerrar.

---

## Alternando entre OpenAI e Gemini

Basta trocar `PROVIDER` no `.env`. **Atenção:** as dimensões dos embeddings diferem entre os provedores (OpenAI `text-embedding-3-small` = 1536; Gemini `models/embedding-001` = 768). Ao trocar de provedor:

- Use uma coleção diferente (`PG_VECTOR_COLLECTION_NAME=pdf_documents_gemini`, por exemplo) **ou**
- Recrie o banco: `docker compose down -v && docker compose up -d` e rode `python src/ingest.py` novamente.

---

## Estrutura

```
├── docker-compose.yml      # Postgres + pgvector
├── requirements.txt        # dependências
├── .env.example            # template das variáveis de ambiente
├── document.pdf            # PDF a ser ingerido
├── src/
│   ├── providers.py        # fábrica de embeddings e LLM (OpenAI ou Gemini)
│   ├── ingest.py           # carrega o PDF, faz chunking e grava no pgvector
│   ├── search.py           # similarity_search_with_score + prompt + LLM
│   └── chat.py             # loop CLI
└── README.md
```

---

## Parâmetros fixos do desafio

- Chunking: `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)`
- Busca: `similarity_search_with_score(query, k=10)`
- Prompt: conforme enunciado, com recusa padrão para perguntas fora do contexto

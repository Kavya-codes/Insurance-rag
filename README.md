# Insurance RAG Assistant

Ask questions about Indian health insurance rules and AB PM-JAY, and get answers with numbered citations. When the documents don't support an answer, the assistant is designed to abstain.

## Features

- Heading-aware chunking
- Hybrid retrieval: BM25 + dense embeddings, merged with Reciprocal Rank Fusion
- Cross-encoder reranking with FlashRank (ONNX, no PyTorch)
- Cited answers generated with Gemini
- Score-threshold abstention for out-of-scope questions
- Short follow-up questions
- React web interface served by FastAPI
- Rate limiting and CORS

## How it works

```
Question -> BM25 + Gemini embeddings -> RRF -> FlashRank rerank
         -> below threshold? abstain : Gemini answer with citations
```

## Tech stack

Python, FastAPI, NumPy, Gemini API, FlashRank, React, TypeScript, Vite, Tailwind CSS, GitHub Actions, Render

## Project structure

```
insurance-rag/
  src/insurance_rag/   RAG pipeline and API
  data/raw/            source documents
  data/golden/         40 evaluation questions
  tests/               offline tests
src/                   React interface
render.yaml            Render deployment settings
```

## Run locally

Requires Python 3.12 and Node 22. Run from the repository root.

```bash
npm install && npm run build
pip install -e "./insurance-rag[dev]"
export GEMINI_API_KEY=your_key      # PowerShell: $env:GEMINI_API_KEY="your_key"
python -m insurance_rag.cli ingest
uvicorn insurance_rag.api:app
```

Open http://localhost:8000.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Service and index status |
| POST | `/api/ask` | Ask a question: `{"question": "..."}` |
| GET | `/api/documents` | Indexed documents |
| GET | `/api/report` | Evaluation report, if one is available |

## Tests and evaluation

```bash
cd insurance-rag
python -m pytest -q                          # offline, uses test stubs
python -m insurance_rag.cli eval --skip-llm  # real retrieval, needs the key
```

Metrics from the current pipeline are not published here yet. The older `reports/latest.md` predates this setup and should not be quoted.

## Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md). On Render's free plan, the first request after a quiet period is slow.

## Limitations

- The documents in `data/raw/` are a small demonstration set, not a complete or authoritative copy of the regulations.
- The abstention threshold has not yet been tuned for FlashRank.
- This is a portfolio project, not insurance, legal or medical advice.
- Do not enter personal or policyholder information.

## Author

Kavya, [@Kavya-codes](https://github.com/Kavya-codes)

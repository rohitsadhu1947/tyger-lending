# Tyger Capital Product Assistant

RAG-powered product training assistant for Tyger Capital sales agents and managers, focused on Tyger's lending products and policies.

## Architecture

A two-tier knowledge base ensures accuracy and clear sourcing:

| Tier | Source | Trust | Usage |
|------|--------|-------|-------|
| **Tier 1** | Official Tyger policies (MSME, RMB schedule of charges, supply chain financing, co-lending, KYC/AML, etc.) | Highest | Quoted verbatim with page references |
| **Tier 1** | Official Tyger product pages | High | Quoted verbatim |
| **Tier 2** | Industry research (general lending context) | Contextual | Always labelled "Industry reference — not Tyger-specific" |

## Folder Structure

```
tyger-lending/
├── data/
│   ├── 01_official_policies/    ← Official Tyger policy PDFs
│   ├── 02_official_products/    ← Official Tyger product PDFs
│   └── 03_industry_research/    ← Industry context PDFs
├── backend/
│   ├── app/
│   │   ├── api/                 ← FastAPI routes
│   │   ├── ingestion/           ← PDF parsing, chunking, embedding
│   │   ├── rag/                 ← Retriever, prompt builder, chain, guardrails
│   │   └── main.py
│   ├── chroma_data/             ← ChromaDB vector store (gitignored)
│   ├── venv/                    ← Python venv (symlinked to insurance repo)
│   └── requirements.txt
└── frontend/                    ← React + Vite + TypeScript
```

## Local Setup

### Prerequisites
- Python 3.11+
- Node.js 18+
- API keys: Anthropic, Sarvam (for voice)

### Backend

```bash
cd backend
source venv/bin/activate           # or create fresh: python3 -m venv venv && pip install -r requirements.txt
cp .env.example .env               # add your API keys
uvicorn app.main:app --reload --port 8003
```

### Frontend

```bash
cd frontend
npm install                        # or symlink to existing node_modules
npm run dev -- --port 5174
```

## Ingestion

Drop PDFs into the appropriate `data/` subfolder, then:

```bash
cd backend
source venv/bin/activate
python -m app.ingestion.ingest
```

The ingestion script tags each chunk with `source_type` (`official_policy`, `official_product`, or `industry_research`) based on the folder it came from.

## Ports

| Service | Port |
|---------|------|
| Backend | 8003 |
| Frontend | 5174 |

## Compliance Notes

- Specific facts (rates, fees, eligibility numbers, charges) are quoted **only** from Tier 1 sources
- Industry research is used for **conceptual context only** and always labelled as such
- Every answer includes source references for verification
- The bot says "I don't have that information" when official sources are silent — it never fabricates

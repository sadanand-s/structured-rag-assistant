# Structured RAG Assistant

A simple, clean **Structured RAG (Retrieval-Augmented Generation)** web app built by 2nd-year AI & Data Science students. Upload any **CSV**, **Excel (`.xlsx`)**, or **JSON** file and ask questions in plain English.

---

## How It Works

```mermaid
flowchart LR
    A[Upload CSV / XLSX / JSON] --> B[Pandas Cleaning]
    B --> C[(SQLite)]
    B --> D[Gemini Embeddings]
    D --> E[(ChromaDB)]
    Q[User Question] --> F[Gemini Query Understanding]
    F --> C
    F --> E
    C --> G[Gemini Grounded Answer]
    E --> G
```

1. **Upload:** Reads CSV, `.xlsx`, or JSON with Pandas, cleans missing text values, and keeps numeric `NULL`s intact for accurate `SUM`/`AVG`.
2. **Index:** Stores the structured table in SQLite and row embeddings (`gemini-embedding-001`) in ChromaDB.
3. **Ask:** Gemini decides whether to run a read-only SQLite `SELECT` query, a ChromaDB semantic similarity search, or both.
4. **Answer:** Displays a grounded answer based strictly on retrieved rows, along with an expandable SQL query and source rows.

---

## Tech Stack

- **UI:** Streamlit (minimal dark theme, no emojis)
- **LLM:** Google Gemini (`google-genai`, default: `gemini-3.5-flash-lite`)
- **Embeddings:** `gemini-embedding-001`
- **Structured DB:** SQLite (read-only URI mode + `set_authorizer` + `SELECT`-only validation)
- **Vector DB:** ChromaDB (persistent local store)
- **Data Processing:** Pandas + OpenPyXL

---

## Project Structure

```text
structured-rag-assistant/
├── app.py                  # Minimal Streamlit upload & chat UI
├── data_processor.py       # Reads CSV/XLSX/JSON and cleans missing values
├── database.py             # SQLite storage and validated read-only SELECT execution
├── vector_store.py         # ChromaDB persistent indexing and semantic search
├── gemini_client.py        # Official google-genai SDK wrapper
├── rag_pipeline.py         # 4-step Structured RAG pipeline
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── .gitignore              # Keeps .env, .venv, and local DBs out of Git
└── .streamlit/config.toml  # Dark-theme configuration
```

---

## Setup & Run

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install packages
pip install -r requirements.txt

# 3. Configure Gemini API key
copy .env.example .env
# Edit .env and set GEMINI_API_KEY=your_key_here

# 4. Run locally
streamlit run app.py
```

Open `http://localhost:8501`, upload a file in the sidebar, and ask your question.

---

## Safety & Reliability

- Read-only SQLite queries (`mode=ro` + custom `set_authorizer`)
- Only single `SELECT` (or `WITH ... SELECT`) statements allowed
- Destructive keywords (`DROP`, `DELETE`, `INSERT`, `ALTER`, `PRAGMA`, etc.) and system tables are blocked
- API keys are loaded strictly from `.env` and never exposed in logs or the UI

## License

MIT License

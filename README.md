# Structured RAG Assistant

Hi! I built this **Structured RAG (Retrieval-Augmented Generation)** web app as part of my 2nd-year AI & Data Science learning journey. The goal was to move beyond basic PDF chatbots and explore how LLMs can reliably answer questions over **structured datasets** (CSV, Excel, and JSON) without hallucinating numbers.

Instead of blindly stuffing an entire spreadsheet into a prompt, this app combines:
- **SQLite** for exact counts, sums, averages, filtering, and rankings
- **ChromaDB + Gemini Embeddings** for semantic search over text columns (like customer complaints or notes)
- **Google Gemini (`google-genai` SDK)** for query understanding, choosing the right retrieval strategy, and generating grounded answers

---

## Architecture & Workflow

```mermaid
flowchart LR
    A[CSV / XLSX / JSON Upload] --> B[Pandas Cleaning & Type Detection]
    B --> C[(SQLite Database)]
    B --> D[Gemini Embeddings]
    D --> E[(ChromaDB Vector Store)]
    Q[User Question] --> F[Step 1: Gemini Query Understanding]
    F --> G{Step 2: Retrieval Mode}
    G -->|Exact Math / Filtering| C
    G -->|Semantic Similarity| E
    G -->|Hybrid| C
    G -->|Hybrid| E
    C --> H[Step 3: Gemini Grounded Reasoning]
    E --> H
    H --> I[Step 4: Answer + SQL + Source Rows]
```

1. **Query Understanding:** Gemini reads the question + dataset schema (column names, SQL types, sample rows) and plans whether to run **SQL**, **vector search**, or **hybrid retrieval**.
2. **Data Retrieval:** Executes a validated, read-only `SELECT` query in SQLite and/or cosine similarity search in ChromaDB.
3. **Gemini Reasoning:** Gemini receives *only* the retrieved records and is instructed never to invent values. If data is missing, it says so clearly.
4. **Answer Generation:** The Streamlit UI shows the plain-English answer, simple reasoning explanation, generated SQL query (when used), and exact source rows.

---

## Features

- Upload **CSV**, **Excel (`.xlsx`)**, or **JSON** files (plus one-click sample datasets!)
- Automatic **first 10 rows preview**, **column/data-type table**, and **missing-value cleaning report**
- Choice of numeric missing-value strategy (`keep NULL` for exact `AVG`/`SUM`, median fill, or zero fill)
- Hybrid retrieval (**SQLite** + **ChromaDB** powered by `gemini-embedding-001`)
- Safe **read-only SQLite execution** (URI read-only mode + SQLite `authorizer` + `SELECT`-only regex/whitelist validation)
- Clean dark-theme **Streamlit chat interface** (no clutter, simple layout) with SQL query viewer and source record expanders
- Graceful error handling for invalid files, missing API keys, and rate limits (keys are never logged or shown in UI)

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| Frontend | Streamlit |
| Backend | Python |
| LLM & Reasoning | Google Gemini API (`google-genai`, default: `gemini-3.5-flash-lite`) |
| Embeddings | `gemini-embedding-001` |
| Structured Database | SQLite (read-only query mode) |
| Vector Database | ChromaDB (persistent local store) |
| Data Processing | Pandas + OpenPyXL |
| Configuration | `python-dotenv` |

---

## Project Structure

```text
structured-rag/
├── app.py                  # Streamlit dashboard & chat UI
├── data_processor.py       # Reads CSV/XLSX/JSON, cleans nulls, builds row descriptions
├── database.py             # SQLite storage, schema reader, validated read-only SELECT runner
├── vector_store.py         # ChromaDB persistent indexing & semantic search
├── gemini_client.py        # Official google-genai SDK wrapper (text, JSON, embeddings)
├── rag_pipeline.py         # 4-step Structured RAG pipeline
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── .gitignore              # Keeps .env and local runtime DBs out of Git
├── .streamlit/
│   └── config.toml         # Dark-theme Streamlit configuration
├── sample_data/
│   ├── sales_orders.csv    # 30 sample sales orders with customer complaints & blanks
│   └── employees.json      # 10 sample employee records (includes a null salary)
└── README.md
```

---

## Local Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/sadanand-s/structured-rag-assistant.git
cd structured-rag-assistant
```

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Your Gemini API Key
1. Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env`:
   - Windows: `copy .env.example .env`
   - macOS/Linux: `cp .env.example .env`
3. Open `.env` and set your key:
   ```env
   GEMINI_API_KEY=your_actual_api_key_here
   ```
   *(Never commit `.env` to GitHub — it is already listed in `.gitignore`.)*

### 5. Run the Application
```bash
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

---

## Example Questions & Expected Results

### Using `sample_data/sales_orders.csv` (30 records)

| Question | Retrieval Mode | Expected Result |
| :--- | :--- | :--- |
| How many records are in the dataset? | SQLite (`COUNT(*)`) | **30** records |
| What is the total sales amount? | SQLite (`SUM(sales_amount)`) | **$30,860.00** |
| Which product has the highest revenue? | SQLite (`GROUP BY product ORDER BY SUM DESC`) | **Pro Laptop 14** ($10,800.00) |
| Show the top 5 customers. | SQLite (`GROUP BY customer_name LIMIT 5`) | Vikram Patel ($5,935), Aarav Sharma ($3,640), Priya Nair ($3,400), Divya Menon ($2,440), Sneha Kulkarni ($2,090) |
| Find records related to customer complaints. | ChromaDB Semantic Search | Retrieves orders **1003, 1005, 1009, 1013, 1019, 1027** mentioning delays, scratches, flickering screen, billing mismatch, wrong switch, and mount failure |
| Summarize the important insights from this dataset. | Hybrid (SQL + Vector) | Key revenue totals, top categories/products, order status distribution, and recurring complaint themes |

### Using `sample_data/employees.json` (10 records)

| Question | Retrieval Mode | Expected Result |
| :--- | :--- | :--- |
| What is the average salary? | SQLite (`AVG(salary)`) | Calculated accurately over the 9 non-null salaries (**$74,777.78**), without distorting the mean with a fake 0 |

---

## Safety & Reliability

- **Read-only SQLite access:** Query connections use `mode=ro` URI mode and a custom `sqlite3` `set_authorizer` callback.
- **SQL validation:** Only a single `SELECT` (or `WITH ... SELECT`) statement is permitted. Destructive keywords (`DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `PRAGMA`, etc.) and internal `sqlite_*` tables are blocked.
- **Table whitelisting:** Queries can only touch tables created from user uploads.
- **No secret leakage:** API keys are loaded via `python-dotenv`, never hardcoded, and scrubbed from error messages.
- **Grounded answers:** System instructions require Gemini to answer strictly from retrieved rows and clearly state when information is unavailable.

---

## What I Learned Building This Project

- Designing a **hybrid retrieval pipeline** instead of relying on only SQL or only embeddings
- Why **keeping numeric `NULL`s** matters for honest statistical aggregations (`AVG`/`SUM`)
- How to harden LLM-generated SQL with **defense-in-depth** (prompt rules + regex/whitelist validation + SQLite read-only mode + `set_authorizer`)
- Working with the current **Google Gen AI SDK (`google-genai`)** and **ChromaDB** persistent collections

---

## Possible Next Improvements

- Multi-table SQL `JOIN` support when uploading two related CSVs (e.g., `orders.csv` + `customers.csv`)
- Automatic Matplotlib / Plotly charts for ranking and trend queries
- Export chat answers & retrieved tables as CSV/PDF reports
- Evaluation test suite measuring SQL accuracy and semantic recall

---

## License

MIT License — feel free to fork, study, and build on this project!

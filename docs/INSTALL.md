# Installation

Tested on **Python 3.11** (Windows and Ubuntu CI). No paid data subscription is needed.

```bash
git clone https://github.com/koushiksoppa/ai-trading-analytics-platform.git
cd ai-trading-analytics-platform
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt      # exact, tested versions
pip install -e . --no-deps                # installs the qtap package (src layout)
cp .env.example .env                      # optional settings, see CONFIGURATION.md
pip check
pytest                                    # full offline suite
```

`requirements.txt` holds minimum versions and installs the package itself (`-e .`). Streamlit
Community Cloud uses it, because it only runs `pip install -r requirements.txt`.

## Run

```bash
streamlit run src/qtap/dashboard/app.py   # dashboard
uvicorn qtap.api.main:app --port 8000     # REST API (docs at /docs)
python -m qtap --help                     # CLI
```

## Optional components

| Component | How to enable | Without it |
|---|---|---|
| AI assistant and AI summaries | `OPENAI_API_KEY`, or `LLM_PROVIDER=groq` with `GROQ_API_KEY`, in `.env` ([CONFIGURATION.md](CONFIGURATION.md#llm-providers)); disabled on public deployments | Everything else works; the deterministic research workflow still produces reports |
| PostgreSQL | `DATABASE_URL=postgresql+psycopg://...` and `pip install -e .[postgres]` | SQLite in `data/app/` |
| Fresh market data | `python -m qtap download` / `python -m qtap add-index ^NSEBANK` (internet) | The bundled snapshot is used |
| Historical option chains | Upload a CSV in the Options Strategy Lab | NIFTY and BANKNIFTY simulated chains |

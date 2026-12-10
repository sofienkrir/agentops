# AgentOps — Quick Start (Windows + VS Code)

Run AgentOps on your own PC in about 10 minutes. Every command below is for
**PowerShell**, the default terminal in VS Code on Windows. No API key is needed:
the app starts in **demo mode**, which is clearly labelled.

## 1. Install the prerequisites (once)

| Tool | Version | Check with |
|---|---|---|
| Python | 3.11, 3.12 or 3.13 (3.12 recommended) | `py --list` |
| Node.js | 22.12 or newer (LTS) | `node --version` |
| VS Code | any recent | — |

Download Python from <https://www.python.org/downloads/windows/>. During
installation, tick **"Add python.exe to PATH"**. Download Node.js LTS from <https://nodejs.org/>.

## 2. Open the project

1. Unzip `AgentOps_AI_Research_Workflow_Agent.zip`, for example to `C:\Projects\AgentOps`.
2. In VS Code choose **File → Open Folder…** and select the `AgentOps` folder.
3. Open a terminal: **Terminal → New Terminal** (PowerShell).

## 3. Configure (optional in demo mode)

```powershell
Copy-Item .env.example .env
```

Leave `LLM_PROVIDER=demo` to start. Step 9 explains how to connect a real LLM.

## 4. Start the backend (terminal 1)

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000
```

- If `Activate.ps1` is blocked with *"running scripts is disabled on this system"*, run this
  once and then try again:
  `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`
- If you have a different Python version, replace `py -3.12` with `py -3.11` or `py -3.13`.
- The first install downloads about 300 MB of packages (ChromaDB, LangGraph, PyMuPDF…).

The backend is ready when the terminal shows `Uvicorn running on http://127.0.0.1:8000`.
Check it in your browser:

- <http://127.0.0.1:8000/api/v1/health> should return `{"status":"ok",...}`.
- <http://127.0.0.1:8000/docs> shows the interactive API documentation (Swagger).

The `storage/` folder (database, vector index, uploaded PDFs) is created
automatically at the project root.

## 5. Start the frontend (terminal 2)

Click **+** in the terminal panel to open a second terminal, then:

```powershell
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. The Vite dev server forwards `/api` requests to the
backend on port 8000, so both terminals must stay open.

## 6. Try it (2-minute demo)

1. **Documents** → click **Load sample documents** to load four fictional PDFs, which are indexed in seconds.
2. **Research** → click **Example 1**, keep all documents selected, then click **Run research**.
   Watch the eight workflow steps complete.
3. Click **Open report**. Click any citation chip (e.g. `[E3] …, p. 1`) to see the exact passage,
   then click **Open the PDF at page N**.
4. **Observability** → inspect the tool calls, retrieval results and verification events.
5. **Retrieval Lab** → compare the BM25, vector and hybrid search modes on your own query.

## 7. Run the tests

With the backend virtual environment active, in the `backend` folder:

```powershell
pytest                       # 136 tests
pytest --cov=app             # with coverage
ruff check app tests         # lint
```

Frontend, in the `frontend` folder:

```powershell
npm test                     # Vitest component and API-client tests
npm run typecheck
npm run build                # production build in frontend\dist
```

## 8. Run the evaluation and the smoke test

From the **project root**, with the backend virtual environment still active:

```powershell
cd ..
python scripts\run_evaluation.py     # writes data\evaluation\results\
python scripts\smoke_test.py         # needs the backend running (terminal 1)
```

## 9. Connect a real LLM (optional)

Edit `.env` at the project root, then restart the backend (press `Ctrl+C` in terminal 1
and run the `uvicorn` command again).

**Groq** (free tier available; create a key at <https://console.groq.com/keys>):

```ini
LLM_PROVIDER=groq
LLM_API_KEY=gsk_your_key_here
LLM_MODEL=openai/gpt-oss-120b
```

**Ollama** (runs locally, free, no key needed): install Ollama, run
`ollama pull llama3.1`, then set:

```ini
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=llama3.1
```

The header badge then shows the provider and model instead of "Demo mode". If the
LLM fails or returns invalid output, that step falls back to the deterministic engine
and the fallback appears in Observability.

**Semantic embeddings** (optional; downloads PyTorch and an 80 MB model):

```powershell
pip install -r requirements-semantic.txt
```

Then set `EMBEDDING_PROVIDER=sentence_transformers` in `.env` and restart. Existing
documents are re-indexed automatically.

## 10. Reset or stop

- **Stop:** press `Ctrl+C` in each terminal.
- **Delete all uploads and indexes** (stop the backend first):
  `python scripts\reset_storage.py`
- **Docker (optional, with Docker Desktop):** `docker compose up --build`, then open
  <http://localhost:8080>.

## Common problems

| Symptom | Fix |
|---|---|
| Frontend shows "Cannot reach the AgentOps backend" | Terminal 1 must be running `uvicorn` on port 8000. |
| `py` is not recognised | Reinstall Python with "Add to PATH", or use `python -m venv .venv`. |
| `npm install` fails with an engine error | Upgrade Node.js to 22.12 or newer. |
| Port 8000 or 5173 is already in use | `uvicorn app.main:app --reload --port 8001` and set `$env:VITE_PROXY_TARGET="http://127.0.0.1:8001"` before `npm run dev`. |
| Header still says demo mode, with "LLM_PROVIDER=groq but LLM_API_KEY is empty." | Add the key to `.env` (project root) and restart the backend. |
| A PDF fails with "no extractable text" | It is a scanned image PDF; AgentOps has no OCR. |

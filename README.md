# OpenSight

OpenSight is a worldwide, interactive Open-Source Intelligence (OSINT) browser. Instead of dumping a raw firehose of duplicate news links on you, it pulls live global reporting, groups related stories into single events, checks how many independent outlets actually corroborate them, plots them on a world map, and lets you dig into any incident with an optional AI analyst.

No API keys are required to run or browse it.

## Why I built this

When you search breaking global events—whether it's Red Sea shipping disruptions, subsea cable faults, or a sudden wave of cyberattacks—you usually run into two problems:

1. **Wire noise:** 15 outlets rewrite the exact same story, while sports and lifestyle bursts drown out actual security or infrastructure news.
2. **Rumors vs. real events:** A single unverified blog post looks the same in a feed as an incident confirmed by five independent newsrooms.

OpenSight tries to solve both by putting classical ML and source-corroboration math in front of an interactive map, while keeping AI synthesis optional and strictly grounded in the collected articles.

## What it does

- **Global search & map exploration:** Search any country, city, topic, or chokepoint (e.g. `Red Sea shipping`, `Taiwan Strait`, `ransomware`, `Panama Canal`), or just click anywhere on the world map to pull live OSINT for that area.
- **Live keyless feeds with failover:** Queries the **GDELT 2.0 DOC API** first, automatically fails over to **Google News RSS** when GDELT rate-limits, and includes an offline global demo dataset if you're disconnected. Results are cached server-side for 10 minutes so hosted instances stay fast.
- **Strict OSINT filtering:** Enabled by default to strip out sports, entertainment, and lifestyle fluff (with a toolbar toggle if you ever want raw unfiltered results).
- **Event clustering & anomaly scoring:** Uses TF-IDF/LSA embeddings + `DBSCAN` (combining text similarity, geographic distance, and time delta, with a semantic gate so unrelated stories in the same country don't merge) and `IsolationForest` to flag unusual surges in reporting velocity.
- **Corroboration & uncertainty:** Scores every cluster from `0–100` using Dempster-Shafer source discounting ($r_c = 1 - e^{-N/\tau}$). Single-source stories get heavily dampened and flagged with high epistemic uncertainty, while multi-outlet events rise to the top. Every dossier also includes a breakdown of *why* it got its score.
- **Clean world map:** Uses free, keyless Esri Dark Canvas, Satellite, and OpenStreetMap tiles, browser geolocation ("My Location"), a collapsible "Focus Map" mode, grouped location hub markers (`×N` popups instead of overlapping pins), and overlays for major maritime chokepoints and subsea fiber corridors.
- **Bring-your-own AI analyst (optional):** Clicking any cluster opens an instant, zero-token deterministic brief. When you want deeper synthesis or want to ask follow-up questions about the sources, you can use either a **local Ollama** model (like `mistral` or `llama3.2`) or plug in your own **OpenAI**, **Google Gemini**, **Anthropic Claude**, or OpenAI-compatible API key.
  - *Hosted safety:* Keys entered in the browser UI live strictly in your browser (`sessionStorage` by default, with a checkbox to wipe on session close) and are sent per-request via headers. They are never saved on the server.
- **Pinned leads & Markdown export:** Pin clusters across different searches into a watchlist and export a clean Markdown digest.

## Running it locally

Requires Python 3.10+.

```bash
# Optional: set up a virtual environment
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the server (FastAPI + Uvicorn)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# Or run with Python's built-in multi-threaded server (no uvicorn needed)
python -m src.api.main
```

Then open **http://localhost:8000/** in your browser.

### With Docker Compose (includes optional Ollama)

```bash
docker compose up --build
```

## Deploying to the web

The root `Dockerfile` packages the API, static frontend, and a `/health` endpoint using lean dependencies (no multi-GB PyTorch install), so it deploys cleanly to **Railway**, **Render**, **Fly.io**, or **Cloud Run** out of the box.

It respects the standard `PORT` environment variable automatically. No server-side API keys are needed—visitors can browse live global OSINT right away and optionally add their own LLM key in the browser's AI Settings modal.

### Environment variables

All variables are optional; sensible defaults are built in (see `.env.example`).

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `PORT` | `8000` | Listen port (set automatically by most cloud hosts) |
| `OFFLINE_DEMO_MODE` | `False` | Set `True` to lock the app to the bundled offline dataset |
| `CACHE_TTL_SECONDS` | `600` | How long live query results stay cached in memory |
| `LLM_PROVIDER` | `ollama` | Default server provider (`ollama`, `openai`, `gemini`, `claude`, `openai_compatible`) |
| `LLM_MODEL` | `mistral` | Default model name |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama URL when self-hosting |
| `OPENAI_API_KEY` / `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` | *(empty)* | Optional server-side fallback keys |

## Project layout

```text
├── Dockerfile                 # Production container (FastAPI + frontend + healthcheck)
├── docker-compose.yml         # Local OpenSight + Ollama stack
├── requirements.txt           # Lean Python dependencies
├── data/
│   ├── global_infrastructure.geojson  # Maritime chokepoints & subsea fiber corridors
│   └── sample_global_events.json      # Offline global demo dataset
├── frontend/
│   ├── index.html             # UI markup
│   ├── style.css              # Dark theme & responsive layout
│   └── app.js                 # Leaflet map, grouped markers, AI settings & dossier UI
├── src/
│   ├── config.py              # Regions, domains, weights & env loading
│   ├── ingestion/             # GDELT/RSS harvester, gazetteer, infrastructure correlator
│   ├── ml_engine/             # Embeddings, DBSCAN clusterer, IsolationForest, evidential scoring
│   ├── adversarial_model/     # 4-state situation escalation classifier
│   ├── nlp_extractor/         # Stateless REST adapters (Ollama/OpenAI/Gemini/Claude) & prompts
│   ├── xai/                   # Feature attribution & counterfactual explanations
│   └── api/                   # TTL-cached service & FastAPI / ThreadingHTTPServer
└── tests/                     # Unit & integration tests
```

## API overview

- `GET /health` — Health check probe.
- `GET /api/intel?q=&online=true&region=GLOBAL&domain=ALL&hours=72&strict=true` — Search, cluster, and score global OSINT.
- `GET /api/intel/{cluster_id}` — Instant deterministic dossier, XAI breakdown, and source links.
- `POST /api/intel/{cluster_id}/synthesize` — Run AI dossier synthesis using `X-LLM-*` request headers.
- `POST /api/intel/{cluster_id}/ask` — Ask a follow-up question grounded in the cluster's articles.
- `GET /api/geocode/reverse?lat=&lon=` — Reverse-lookup nearest location for map clicks.
- `GET /api/layers/global` — Global chokepoints & subsea cable GeoJSON.
- `GET /api/settings/ai` & `POST /api/settings/ai/test` — Provider metadata and connection test.
- `POST /api/brief/export` — Export active top results or pinned leads as Markdown.

## Tests

```bash
python -m unittest discover tests -v
```

---
title: FlytBase Drone Security Analyst Agent
emoji: 🚁
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# FlytBase Drone Security Analyst Agent

Self-contained drone security analyst prototype with zero external API dependencies:
- **Backend**: Python, FastAPI, Pydantic, SQLite + FTS5
- **Vision & Analytics**: Pillow CV (luminance, edge density, RGB thermal/vehicle masks) + 2-Tier Edge Triage + Stateful Entity/Loitering Rules + optional local **Ollama** (`llama3.2` / `llava`)
- **Cloud Hosting**:
  1. **Render**: Connect repo using the included `render.yaml`.
  2. **Hugging Face Spaces (Docker)**: Push repo to a Docker Space (`sdk: docker`, `app_port: 7860`).

## Run Locally
```bash
source .venv/bin/activate
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

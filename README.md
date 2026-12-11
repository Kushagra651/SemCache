# SemCache — Semantic Caching & Complexity-Based LLM Router

A deployable, full-stack LLM inference optimization gateway that cuts API latency and token spend by combining **semantic caching**, **complexity-based model routing**, and **automatic provider failover**.

## Architecture

```
Prompt ─▶ [ Embedder (Gemini text-embedding-004 / Local 512d NumPy) ]
              │
              ▼
        [ Semantic Cache-Aside (In-Memory NumPy Matrix + SQLite) ]
              ├─ Similarity ≥ Threshold ──▶ CACHE_HIT (<15ms, $0)
              └─ Cache Miss
                    │
                    ▼
              [ Complexity Router (Strategy Pattern) ]
                    ├─ SIMPLE  ──▶ Fast Tier  (llama-3.1-8b-instant / gemini-2.5-flash)
                    └─ COMPLEX ──▶ Heavy Tier (llama-3.3-70b-versatile / gemini-2.5-flash)
                          │
                          ▼ (On HTTP 429 / Timeout)
                    [ Automatic Provider Failover ]
```

## Project Structure

- `backend/` — FastAPI + Pydantic v2 + NumPy + SQLite gateway (Dockerized for Render / HF Spaces)
- `frontend/` — Next.js App Router + TypeScript + Tailwind CSS + `lucide-react` dashboard (Vercel-ready)
- `eval/` — Evaluation script measuring Cache Hit Rate, Near-Miss False-Hit Rate, and Hit vs. Miss p50/p95 latency

## Quickstart (Local)

### 1. Backend
```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
*(Works out of the box in realistic simulation mode; set `GROQ_API_KEY` and/or `GEMINI_API_KEY` to hit live free-tier APIs.)*

### 2. Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000`.

### 3. Tests, QQP Evaluation & Load Testing
```bash
cd backend
pytest -v
python ../eval/benchmark.py
python ../eval/qqp_benchmark.py          # Threshold sweep (0.80–0.92) on QQP pairs
python ../eval/qqp_benchmark.py --hf --live --threshold 0.84  # Live HF QQP + real Gemini/Groq APIs
python ../eval/load_test.py --requests 200 --concurrency 20  # Throughput & p95/p99
```

### Measured Benchmarks
- **Live HuggingFace QQP (`hf-qqp-40`, `gemini-embedding-001`, threshold `0.84`)**:
  - **Cache Hit Rate**: `66.7%` | **False-Hit Rate**: `14.3%` | **Precision**: `66.7%`
  - **Hit Latency**: p50 `1319.5 ms` / p95 `1717.7 ms` (includes remote embedding API call)
  - **Miss Latency**: p50 `3031.8 ms` / p95 `3367.8 ms` (~56% p50 latency reduction)
- **Async Concurrency Load Test (`200` requests, `concurrency=20`, single uvicorn worker)**:
  - **Throughput**: `73.5 req/s` | **Error Rate**: `0.00%` | **p50 / p95**: `258.2 ms` / `302.1 ms`

## Free-Tier Deployment

- **Backend**: Deploy `backend/` using `render.yaml` on Render (Free Web Service, Docker) or Hugging Face Spaces (Docker SDK).
- **Frontend**: Deploy `frontend/` on Vercel with `NEXT_PUBLIC_API_URL` pointing to your deployed backend URL.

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
- **1,000-Pair HuggingFace QQP Threshold Sweep (`hf-qqp-1000`, `onnx-bge-small-en-v1.5` + Numeric/Entity Guard)**:
  | Threshold | Hit Rate | False-Hit Rate (Guarded) | Raw False-Hit (No Guard) | Precision | Hit p50 |
  |---:|---:|---:|---:|---:|---:|
  | `0.80` | `72.2%` | `21.7%` | `35.2%` | `61.8%` | `7.53 ms` |
  | `0.84` | `65.7%` | `15.2%` | `24.5%` | `67.8%` | `7.45 ms` |
  | `0.88` | `57.2%` | `8.6%` | `14.1%` | `76.3%` | `7.48 ms` |
  | `0.92` | `42.2%` | `4.2%` | `6.4%` | `83.1%` | `7.48 ms` |
- **Live Gemini API QQP Baseline (`hf-qqp-40`, `gemini-embedding-001`, threshold `0.84`)**:
  - **Hit p50**: `1319.5 ms` vs. **Miss p50**: `3031.8 ms` (~56% reduction; ONNX reduces hit p50 further to `7.48 ms`).
- **Async Concurrency Load Test (`200` requests, `concurrency=20`, single uvicorn worker, `onnx-bge-small-en-v1.5`)**:
  - **Throughput**: `68.0 req/s` | **Error Rate**: `0.00%` | **p50 / p95 / p99**: `277.7 ms` / `373.8 ms` / `392.2 ms`

## Free-Tier Deployment

- **Backend**: Deploy `backend/` using `render.yaml` on Render (Free Web Service, Docker) or Hugging Face Spaces (Docker SDK).
- **Frontend**: Deploy `frontend/` on Vercel with `NEXT_PUBLIC_API_URL` pointing to your deployed backend URL.

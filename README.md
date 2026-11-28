<div align="center">

<img src="docs/img/banner.svg" alt="AI Benchmark Lab" width="100%"/>

# AI Benchmark Lab

**A complete, open-source, hardware-aware LLM evaluation platform.**

Discover · Recommend · Download · Benchmark · Compare local large language models —
entirely offline, with **zero third-party dependencies** (Python standard library only).

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-0-2ecc71)
![License](https://img.shields.io/badge/license-MIT-4f8cff)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20Windows-7c5cff)
![Status](https://img.shields.io/badge/tests-62%20passing-2ecc71)

</div>

---

## Table of Contents
- [What it does](#what-it-does)
- [Screenshots & Diagrams](#screenshots--diagrams)
- [Architecture](#architecture)
- [Features](#features)
- [Hardware Integrity (multi-GPU)](#hardware-integrity-multi-gpu)
- [Benchmark Pipeline](#benchmark-pipeline)
- [Quick Start](#quick-start)
- [Docker-free install](#install)
- [API Reference](#api-reference)
- [Testing](#testing)
- [Project Layout](#project-layout)
- [Configuration](#configuration)
- [Security](#security)
- [Known Limitations](#known-limitations)
- [Roadmap](#roadmap)
- [License](#license)

---

## What it does

AI Benchmark Lab turns a multi-GPU workstation into a local LLM evaluation lab:

- **Discovers** real models from Hugging Face, Ollama, LM Studio and any OpenAI-compatible endpoint (no invented metadata).
- **Recommends** models deterministically from your actual hardware (per-GPU VRAM, RAM, KV-cache math) — not via an LLM prompt.
- **Benchmarks** real streaming inference: cold/warm load, TTFT, prompt & generation tok/s, and **independent per-GPU** VRAM/temp/power telemetry.
- **Scores capabilities** with a 14-category deterministic suite (sandboxed code execution; subjective tests labeled).
- **Ranks** models on measured-only leaderboards with comparison charts.
- **Optimizes** configurations (context, multi-GPU strategy) and finds the best measured setup per hardware profile.

> No paid APIs. No cloud AI assistant. No `pip install` required.

---

## Screenshots & Diagrams

### Architecture
![Architecture](docs/img/architecture.svg)

### Benchmark pipeline
![Pipeline](docs/img/pipeline.svg)

### Multi-GPU integrity (dual RTX 3050 6GB + integrated Radeon)
![Multi-GPU](docs/img/multigpu.svg)

### Component flow (Mermaid)
```mermaid
flowchart LR
  U[User] --> UI[Dashboard UI]
  UI --> API[HTTP API server.py]
  API --> HW[hardware.py]
  API --> DISC[discovery.py]
  API --> REC[recommend.py]
  API --> BM[benchmark.py]
  API --> CAP[capabilities.py]
  API --> LB[leaderboard.py]
  BM --> TEL[telemetry.py]
  DISC --> HF[HuggingFace]
  DISC --> OL[Ollama]
  DISC --> LM[LM Studio]
  BM --> OL
  BM --> LM
  API --> DB[(SQLite jawbs.db)]
  CAP --> DB
  BM --> DB
```

---

## Features

| Area | Details |
|---|---|
| **Hardware detection** | CPU model/arch/cores/threads, RAM total+available, **every GPU independently** (per-GPU VRAM, temp, power, util), CUDA/ROCm/Vulkan/CPU capabilities, storage, runtimes, stable hardware fingerprint |
| **Live discovery** | Hugging Face Hub, Ollama (installed + library), LM Studio, configurable OpenAI-compatible endpoints — cached with `verified_at` |
| **Recommendations** | Deterministic fit from real size/quant/context; 6 classes (Full-GPU, Multi-GPU, Hybrid, CPU, Insufficient, Unknown); 11 priorities; diverse results with explanations + evidence |
| **Benchmarking** | Real streaming; cold/warm load, TTFT, prompt tok/s, **generation tok/s**, total duration, peak RAM, **per-GPU peak VRAM**, CPU/GPU util, temp, power; unsupported = `null` |
| **Capability suite** | 14 categories; sandboxed subprocess with rlimits; validated answers; subjective labeled; every prompt/response/score persisted |
| **Queues** | Multi-model/quantization queues; quick/standard/extended; pause/resume/cancel; failure recovery; config fingerprints |
| **Optimization lab** | Sweeps context & multi-GPU strategies; best measured config per hardware fingerprint |
| **Leaderboards** | Overall, fastest, coding, reasoning, tool-calling, instruction-following, memory efficiency, perf/parameter, per-hardware — measured only |
| **Management** | Confirm-gated downloads (Ollama pull with progress, HF file) and deletion |
| **Security** | Loopback bind, sandboxed code, path-traversal protection, untrusted-data handling |

---

## Hardware Integrity (multi-GPU)

Multiple GPUs are treated as **independent physical devices** — never summed into one fake VRAM pool.

- Each GPU has its own `vram_total_mb`, `vram_used_mb`, `temperature_c`, `power_draw_w`, `utilization_pct`.
- Recommendation fit uses the **largest single GPU free VRAM**, then the **sum across devices**, plus KV-cache estimate and runtime overhead.
- Integrated GPUs (e.g. an AMD iGPU with shared memory) are enumerated and flagged `integrated/shared_memory` with `vram_total = null` (unavailable), and are **not** counted as discrete VRAM.
- Peak VRAM is explicitly labeled `per_gpu_device_total` (device-wide, not per-process).

---

## Benchmark Pipeline

```mermaid
sequenceDiagram
  participant UI
  participant API
  participant BM as benchmark.py
  participant HW as hardware.py
  participant TEL as telemetry.py
  participant DB as SQLite
  UI->>API: POST /api/benchmark {model, config}
  API->>BM: run_benchmark(control=job.check)
  BM->>BM: (cold) unload + first request
  loop warm trials
    BM->>TEL: sample per-GPU VRAM/temp/power (0.2s)
    BM->>BM: stream tokens, timestamp each chunk
  end
  BM->>BM: TTFT = first_token_ts - start
  BM->>BM: tok/s = tokens / (last-first)
  BM->>DB: INSERT benchmark (metrics + telemetry)
  API-->>UI: job result (metrics, per-GPU peaks)
```

---

## Quick Start

```bash
git clone https://github.com/tbwcheatwood-hue/ai-benchmark-lab.git
cd ai-benchmark-lab

./scripts/install.sh      # verifies Python + sqlite, initializes DB
./scripts/start.sh        # serves http://127.0.0.1:8787
# open http://127.0.0.1:8787
./scripts/stop.sh
```

Or directly:

```bash
python3 run.py                       # serve on 127.0.0.1:8787
python3 run.py --host 0.0.0.0 --port 9000
python3 run.py --detect              # print detected hardware as JSON
python3 run.py --selftest            # live end-to-end self-test
```

**Windows:** `scripts\install.bat`, `scripts\start.bat`, `scripts\stop.bat`.

---

## Install

Requirements: **Python ≥ 3.10** (uses only the standard library). No `pip install` needed.

```bash
python3 -c "import sqlite3; print(sqlite3.sqlite_version)"   # sanity check
python3 -c "from backend import db; db.init_db()"            # create data/jawbs.db
```

Optional packaging metadata is in `pyproject.toml` (zero runtime deps).

---

## API Reference

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | health + version |
| GET | `/api/hardware?refresh=1` | detect hardware (multi-GPU) |
| GET | `/api/telemetry` | live per-GPU/CPU/RAM sample |
| POST | `/api/discover` | live discovery (HF/Ollama/LM Studio) |
| GET | `/api/catalog` | cached catalog |
| GET | `/api/models/installed` | installed models |
| POST | `/api/recommend` | hardware-aware recommendations |
| POST | `/api/benchmark` | start benchmark job → `job_id` |
| POST | `/api/capabilities` | start capability suite job |
| POST | `/api/optimize` | start optimization job |
| POST/GET | `/api/queue`, `/api/queues`, `/api/queue/<id>` | queues |
| GET/POST | `/api/jobs`, `/api/jobs/<id>/(pause\|resume\|cancel)` | job control |
| GET | `/api/leaderboard` | measured leaderboards |
| GET | `/api/benchmarks`, `/api/benchmarks/export?format=csv\|json` | history/export |
| POST | `/api/download`, `/api/models/delete` | require `confirm:true` |
| GET | `/api/diagnostics`, `/api/settings` | diagnostics/settings |

Long work runs in background jobs; poll `/api/jobs/<id>`.

---

## Testing

```bash
python3 -m unittest discover -s tests -v
```

**62 tests** across unit / integration / e2e:

- Unit: hardware structure + GPU independence, recommendation classes/diversity/priority, capability validators, **sandboxed execution (correct/wrong/timeout/memory-bomb/dangerous-import)**, SQLite round-trips, leaderboard measured-only ranking, **job serialization + pruning**.
- Integration (auto-skip if offline): live HF/Ollama discovery, real Ollama inference, **OpenAI-compatible token accounting (LM Studio)**.
- E2E: boots the real HTTP server on an ephemeral port; health/static/recommend/leaderboard, 400/428 guards, path-traversal block, **cancel route**.

Mock fixtures are used only inside isolated unit tests and never presented as genuine results.

---

## Project Layout

```
ai-benchmark-lab/
├── run.py                 # entry point (serve / --detect / --selftest)
├── backend/               # stdlib-only backend
│   ├── config.py  db.py  hardware.py  telemetry.py
│   ├── discovery.py  recommend.py  benchmark.py  capabilities.py
│   ├── optimize.py  leaderboard.py  jobs.py  downloads.py  server.py
├── frontend/              # vanilla JS + CSS dashboard
│   ├── index.html  app.js  styles.css
├── tests/                 # 62 unit/integration/e2e tests
├── scripts/               # install/start/stop (Linux + Windows)
├── docs/img/              # diagrams used in this README
├── data/                  # SQLite DB, config (gitignored)
└── exports/               # exported reports
```

---

## Configuration

Settings live in `data/config.json` (editable) and via `POST /api/settings`. See `config.example.json`.
Secrets (optional OpenAI-compatible keys) are stored locally and masked in API responses.

---

## Security

- Binds to **loopback by default**.
- **Sandboxed** code execution: dangerous-construct rejection + OS resource limits (AS/CPU/NPROC/FSIZE) + temp cwd + timeout.
- **Path-traversal** protection on downloads and static file serving.
- Downloaded metadata and model responses are treated as **untrusted text** (never executed).
- No cloud credentials required for core functionality.

---

## Known Limitations

- Memory-fit / KV-cache are **estimates** (real model config not always available); labeled and separated from measurements.
- Multi-GPU *strategy* is recorded as intent; actual split depends on the backend and is reflected in measured per-GPU VRAM.
- Peak VRAM is device-wide (all processes), not per-process.
- ROCm/Vulkan detection is best-effort.
- Creative-writing scoring is structural only and explicitly labeled subjective.
- HF download is single-file resolve; full-repo clone is not automated.

---

## Roadmap

- [ ] Full HF repo snapshot download with integrity hashes
- [ ] llama.cpp / LM Studio native load/unload management
- [ ] More capability cases + optional pluggable AI-judge adapter
- [ ] Wheel packaging + CI workflow

---

## License

MIT — see [LICENSE](LICENSE).

<div align="center">
<sub>Built and verified on real hardware: Ryzen 7 9800X3D · 32 GB RAM · 2× RTX 3050 6 GB · CUDA 13.2 · Ubuntu 26.04 · Python 3.14.</sub>
</div>
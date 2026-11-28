# AERONAV knowledge base

Everything needed to continue this project without re-explaining it (for a new Claude account or a new
team member). Read in this order:

| File | Contents |
|---|---|
| [01-project-overview.md](01-project-overview.md) | The FYP: problem, plan, modules M1–M7, scope, evaluation targets |
| [02-architecture.md](02-architecture.md) | Folders, backend layers, storage layout, background jobs, front-end ↔ backend |
| [03-pipeline.md](03-pipeline.md) | The processing algorithm frame by frame (M2–M5), every threshold, the report rules |
| [04-api-reference.md](04-api-reference.md) | Every REST endpoint with request / response shapes |
| [05-frontend.md](05-frontend.md) | How the React app uses the API: contexts, map maths, each page |
| [06-testing.md](06-testing.md) | Unit / API / end-to-end tests, scenario tools, measured results |
| [07-operations.md](07-operations.md) | Setup, running, demo data, GPU, storage, troubleshooting |
| [08-decisions-and-history.md](08-decisions-and-history.md) | Why things are the way they are, change log, known limits, next steps |

Quick facts
- Backend: `D:\FYP\backend` (FastAPI, Python 3.12, PyTorch CPU, LightGlue, timm DINOv2, FAISS, rasterio).
- Front-end: `D:\FYP\Web Frontend` (React 18 + Vite 5), talks to `/api` (proxied to port 8000).
- Reference code from the feasibility study: `D:\FYP Test` (vloc package, test maps).
- Project plan document: `FYP_Project_Plan22.docx` (Abu Rehan, Sept 2026) — summarised in 01.

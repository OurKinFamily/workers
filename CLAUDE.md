# ourkin/workers — Claude Instructions

> Part of the **ourkin stack** at `/home/stephen/Documents/ourkin/`.
> Siblings: `api`, `app`, `db`, `workshop`, `deploy`. Read the root
> [`../CLAUDE.md`](../CLAUDE.md) first for stack-wide conventions.

Background workers for the ourkin platform — ML processing, face detection, clustering.

## Purpose

Workers handle compute-heavy tasks that don't belong in the API. Each worker is a separate Python package with its own Docker container. They run independently and can be deployed/scaled without touching the API or app.

Workers are the eventual replacement for the file-based face pipeline in
[`../workshop/services/face-recognition/`](../workshop/services/face-recognition/).
Logic (DBSCAN params, InsightFace model choice, crop extraction) is worth carrying
over; file-based I/O (JSON sidecars) is not.

## Structure

```
workers/
  docker-compose.yml    ← runs all workers together
  face/                 ← face detection + clustering worker
    Dockerfile
    requirements.txt
    face/
      extract.py        ← InsightFace detection, crop saving
      cluster.py        ← DBSCAN clustering on embeddings
      __main__.py       ← entry point
```

## Current State

Face worker extract/cluster logic is complete. MariaDB schema and DB access layer written.
`__main__.py` has CLI skeleton for `extract` and `cluster` commands.
Dispatch mechanism (how to trigger workers) is still TBD.

**Not yet adopted.** As of 2026-11-28 **nothing outside this repo reads the
MariaDB `faces` table** — no `pymysql` or `DB_HOST` use in `api/` or `workshop/`.
The live pipeline is still the file-based one in
`../workshop/services/face-recognition/`: per-photo `.faces.json` sidecars plus
the shared `/photos/__faces/clusters/embeddings.npy` + `faces_meta.json` index,
which the api reads directly. The `ourkin-worker-face` container runs `serve`,
which only keeps it alive. Assume workers is dormant when reasoning about what
actually runs.

**Face worker** (`face/`) is the first priority:
- `extract.py` — detect faces in a photo, save crops to `/photos/__faces/crops/`, return embeddings
- `cluster.py` — read embeddings from DB, run DBSCAN, write cluster assignments back
- `db.py` — MariaDB access: upsert_face, all_faces_with_embeddings, cluster run lifecycle

## Decisions Made

- **One container per worker** — face extraction and clustering are separate concerns with different resource profiles (GPU vs CPU)
- **Dispatch mechanism TBD** — options: DB jobs table, Redis queue, file watcher. Not decided yet.
- **MariaDB for ML data** — faces table (embeddings as BLOB), cluster_runs, face_clusters. Person↔face links stay in Neo4j (APPEARS_IN).
- **Crops still written to disk** — `/photos/__faces/crops/` stays as the crop image store; DB holds paths + embeddings
- **PHOTOS_ROOT env var** — all paths relative to this, default `/photos`
- **Embeddings as raw BLOB** — 512 × float32 = 2048 bytes; pack/unpack with `struct`

## MariaDB Schema

```
faces          — one row per detected face; embedding as BLOB
cluster_runs   — one row per DBSCAN run (eps, min_samples, stats)
face_clusters  — face_id → cluster_id mapping per run
```

Schema file: `ourkin/db/maria/schema.sql` (auto-loaded by MariaDB container on first start).
Data files: `ourkin/db/maria/data/` (bind-mounted, gitignored in the graph repo).
Credentials via env vars: `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME`.
Copy `.env.example` → `.env` and fill in passwords before `docker compose up`.

## Key Source Material (workshop)

Logic to port from the file-based pipeline:

| File | What to port |
|------|-------------|
| `../workshop/services/face-recognition/face_recognition/extractors/face_sidecar.py` | InsightFace setup, detection loop, crop saving |
| `../workshop/services/face-recognition/cluster_faces.py` | DBSCAN parameters (**eps=0.3** default), embedding matrix construction. eps=0.4 / min_samples=3 is this worker's own default and `cluster_noise.py`'s — not this file's |
| `../workshop/services/face-recognition/cluster_noise.py` | Noise re-clustering pass |
| `../workshop/services/face-recognition/auto_assign.py` | Gallery-based auto-assignment logic |
| `../workshop/app/services/brain.py` (in ourkin/api) + `../workshop/mm/build_brain.py` | Per-person multi-centroid brain (#57) — already shipped in the api, useful pattern to mirror when workers gain identity-model support |

## Docker

```bash
# Build and run all workers
docker compose up -d

# Face worker only
docker compose up -d face
```

The face container **already** reserves the GPU in `docker-compose.yml` — and
still ran every model on **CPU** until 2026-11-28. `python:3.12-slim` ships
neither CUDA 12 nor cuDNN 9, so creating the CUDA provider failed
(`Failed to create CUDAExecutionProvider. Require cuDNN 9.* and CUDA 12.*`) and
onnxruntime fell back to CPU, which `extract.py` logged at info level. CPU is
~33× slower (461 ms vs 15 ms per photo).

Fixed by `onnxruntime-gpu[cuda,cudnn]` (CUDA + cuDNN as pip wheels) plus
`onnxruntime.preload_dlls()` before the provider is created. `check_on_gpu()`
now raises unless all five models are on CUDA; `FACE_ALLOW_CPU=1` overrides.
`insightface` is pinned at 0.7.3 — 2.x reinstalls the CPU `onnxruntime` wheel
over the GPU one, silently — and the Docker build **fails** if that wheel is
ever present.

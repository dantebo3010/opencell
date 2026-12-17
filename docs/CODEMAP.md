# Where things are

For the big picture, see ["How it fits together"](../README.md#how-it-fits-together) in the README. This page maps each top-level file so you know where to look.

`src/old/` does not exist in this repo. A repo-wide search (`src/`, `server/`, `gateway/`, `scripts/`, tests, and HTML pages) found no imports or references to `src/old/` or `old/`.

Files a first-time contributor most often needs are listed first in `src/`: `live.js`, `live-utils.js`, `api.js`, `hosted.js`, `connect.js`.

## src/ (interface)

- `src/live.js` - "Run it live" panel: wires the form, runs a prediction through the API client, and updates the 3D view and result UI. Talks to `live-utils.js`, `connect.js`, the passed-in API client (`api.js`/`hosted.js` shape), and callbacks into `main.js`.
- `src/live-utils.js` - Pure helpers for the live panel: presets, request building/validation, formatting, result summaries/CSV/JSON, and URL param helpers. Used by `live.js` and `main.js`; no DOM.
- `src/api.js` - Direct CellGemma server client (fetch wrapper). Builds the base URL, normalizes errors, and exposes `health/datasets/genes/gene/sources/predict/share`. Used by `main.js`; helpers are also used by `connect.js` and `hosted.js`.
- `src/hosted.js` - Hosted-service client with the same method shape as `api.js`. Handles device id, session storage, Google sign-in token exchange, run polling/cancel, and talks to the gateway. Used by `main.js`.
- `src/connect.js` - "Bring your own server" flow. Normalizes addresses, tests a server (`/health` then `/datasets`), explains failures, stores/loads connection settings, and renders the connect screen. Used by `live.js` and `main.js`.
- `src/main.js` - App entry point. Picks page mode (app/simulations/benchmarks), wires the 3D scene, examples, live panel, hosted gate, and shared page behavior.
- `src/cell3d.js` - Three.js cell scene: builds the 3D cell, camera/views, labels, picking, gene dots, and render loop. Loaded lazily via `scene-lazy.js`.
- `src/cellmodel.js` - Geometry builders for the cell shell and organelles (membrane, nucleus, ER, Golgi, mitochondria, vesicles). Used by `cell3d.js` and detail/hero builders.
- `src/detail3d.js` - Builds close-up 3D models for dissected parts (nucleus, mitochondrion, ER, Golgi, lysosome, DNA). Used by `cell3d.js`.
- `src/data.js` - Static content for simulations/benchmarks: example definitions, part descriptions, insights, and source links. Used by `main.js`.
- `src/gate.js` - Sign-in/how-to-run gate UI. Loads Google sign-in, shows hosted/own/self-host choices, and hands the choice back to `main.js`.
- `src/genedots.js` - Places gene/protein dots on the 3D cell from a run result and computes per-compartment summaries. Used by `cell3d.js` and `main.js`.
- `src/hero3d.js` - Landing-page hero: loads a sample run and mounts the 3D cell preview. Used by `landing.js`.
- `src/landing.js` - Landing-page entry point: wires nav scroll state, repo links, video picker, motion, slider, and hero mount.
- `src/landing-slider.js` - Before/after slider behavior on the landing page (drag/keyboard and animated bar fill).
- `src/landing-motion.js` - Landing-page reveal/count/scroll motion using GSAP, loaded only when appropriate.
- `src/landing.css` - Styles for the landing page.
- `src/locnote.js` - Loads gene-location data and renders the note under the cell explaining dot placement. Used by `main.js`.
- `src/locations.js` - Pure gene-location logic: compartment mapping, genome position encoding, and enrichment/statistics for run summaries. Used by `genedots.js`, `locnote.js`, and data/build scripts.
- `src/nucleusbowl.js` - Builds the open "bowl" nucleus model used in close-up/detail views. Used by `detail3d.js`.
- `src/organelles.js` - Helpers for placing organelle instances/positions in the cell scene. Used by `cell3d.js`.
- `src/palette.js` - Shared color constants for 3D materials, dots, and UI accents.
- `src/scene-lazy.js` - Lazy proxy that loads `cell3d.js` on demand and replays queued scene calls. Used by `main.js` and `hero3d.js`.
- `src/screen.js` - Canvas "screening field" animation used by the simulations page.
- `src/sdf.js` - Small signed-distance and mesh helpers for procedurally built 3D shapes. Used by `cellmodel.js`.
- `src/clay.js` - Three.js material helpers (matte clay/glass/frosted looks) used by the 3D cell models.
- `src/site.js` - Shared site constants/config (repo/model URLs, runtime config from `window.CELLGEMMA`, footer HTML).
- `src/site.css` - Shared styles for header/buttons/footer/gate and common page chrome.
- `src/style.css` - Main app styles (layout, panels, charts, 3D view overlays, responsive rules).

## server/ (CellGemma model API)

- `server/server.py` - FastAPI app for the model server: routes (`/health`, `/datasets`, `/genes`, `/gene/{symbol}`, `/sources`, `/predict`, `/share`), model loading, and request handling.
- `server/core.py` - Pure model logic: prompt building, gene parsing, decoder feature prep, and scoring helpers. Used by `server.py` and tests.
- `server/guard.py` - Optional server protections: API key check, CORS config, per-IP rate limit, queue cap, and safe share payload cleaning. Used by `server.py`.
- `server/sources.py` - Fetches/caches public source metadata (Hugging Face, CELLxGENE, MyGene) for `/sources` and `/gene`. Used by `server.py`.
- `server/requirements.txt` - Python dependencies for the model server.
- `server/Dockerfile` - Container image definition for running the model server.
- `server/docker-compose.yml` - Compose config for local/containerized server runs.
- `server/run.sh` - Background launcher (`start|stop|status|logs`) for the server process.
- `server/start.sh` - Convenience launcher for the server in the explorer setup.
- `server/README.md` - Server-specific setup and API notes.
- `server/.gitignore` - Ignores local server artifacts (for example virtualenv/cache files) from git.
- `server/tests/` - Pytest tests for server logic/API (includes live/network-marked tests).

## gateway/ (hosted front door)

- `gateway/app.py` - FastAPI gateway app: Google sign-in/session endpoints, quota checks, run submission/poll/cancel, and proxying to backend model servers.
- `gateway/auth.py` - Google ID token verification and signed gateway session tokens; also deterministic ID scrambling helpers.
- `gateway/config.py` - Gateway settings loaded from environment variables with defaults.
- `gateway/scheduler.py` - In-memory queue/scheduler over GPU backends: health checks, dispatch, retries/failover, result retention, and refunds on failed dispatch.
- `gateway/store.py` - SQLite usage counters (account/device/network) with reserve/refund/prune operations.
- `gateway/learn.py` - Optional anonymous JSONL run log (no account/device/IP identity), used for usage learning.
- `gateway/requirements.txt` - Python dependencies for the gateway.
- `gateway/README.md` - Gateway-specific setup and operations notes.
- `gateway/tests/` - Pytest tests for gateway auth, quotas, queueing, proxy behavior, and privacy properties.

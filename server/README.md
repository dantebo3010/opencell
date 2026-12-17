# CellGemma API

Serves `google/cellgemma-e4b` (Apache 2.0) over HTTP for the explorer. Research use only.

## Where it runs
Any machine with an NVIDIA GPU (about 24 GB or more) and PyTorch. The weights are about 16 GB. The server listens on port 8811.

## Run
    ./start.sh          # the explorer's own launcher
    ./run.sh start | stop | status | logs    # a background launcher, uses $CELLGEMMA_HOME (default ~/cellgemma)

## Routes
| Route | What |
| --- | --- |
| `GET /health` | model, GPU, load time, call and error counters |
| `GET /datasets` | the 13 decoders, with real control cells shipped per dataset |
| `GET /genes?q=MY` | genes that have a knowledge-graph sentence |
| `GET /gene/MYC` | what a gene is, from NCBI Gene through MyGene.info (cached 1 h, works while the model loads) |
| `POST /share` | a visitor sends one run back, only with `consent: true`; off unless `CELLGEMMA_SHARE_DIR` is set |
| `GET /sources` | live counts from CELLxGENE, Tahoe-100M and the model's Hugging Face page (cached 1 h) |
| `POST /predict` | one prediction: dataset, perturbation, control cell, sampling |

## Protection for a public server
Off unless you set it: `CELLGEMMA_API_KEY`, `CELLGEMMA_CORS`, `CELLGEMMA_RATE_PER_MIN`, `CELLGEMMA_MAX_QUEUE`, `CELLGEMMA_TRUST_PROXY`, `CELLGEMMA_SHARE_DIR`. See `guard.py` and `../docs/CONNECT.md`.

## Tests
    python -m pytest -m "not live and not network"          # logic and API with a stand-in model
    python -m pytest -m network                             # public data sources
    CELLGEMMA_URL=http://localhost:8811 python -m pytest -m live   # the real model

## Answer length
The model's gene list is cut by a token budget, not a gene count. `compare_lengths.py` compares answers at different lengths against a running server; the findings and the settings to record are in `../docs/GENE-LIST-LENGTH.md`.

"""HTTP API around google/cellgemma-e4b. Runs on a GPU machine.

    HF_HOME=~/cellgemma/hf ./venv/bin/uvicorn server:app --host 0.0.0.0 --port 8811

Research use only. The card says CellGemma is non-conversational and not for clinical use; the API
refuses anything that is not a prediction request and says so in every response.
"""
from __future__ import annotations

import json
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field

import core
import guard
import sources

MODEL_ID = os.environ.get("CELLGEMMA_MODEL", "google/cellgemma-e4b")
NOTICE = "Research use only. Predictions are hypotheses to test in the lab, not clinical advice."

STATE: dict = {"ready": False, "loading": False, "error": None, "started": time.time(), "calls": 0, "errors": 0}
GEN_LOCK = threading.Lock()  # one generation at a time on the single GPU


def _load_json(name: str):
    from huggingface_hub import hf_hub_download

    with open(hf_hub_download(MODEL_ID, name), encoding="utf-8") as f:
        return json.load(f)


def load_all():
    """Load tokenizer, model, shared data. Decoders load on first use."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    STATE["loading"] = True
    t0 = time.time()
    try:
        tok = AutoTokenizer.from_pretrained(MODEL_ID)
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", dtype=torch.bfloat16).eval()
        STATE.update(
            tok=tok, model=model, device=str(model.device), dtype="bfloat16",
            controls=_load_json("controls_sample.json"), kg=_load_json("kg_sentences.json"),
            decoders={}, decoder_cls=core.make_decoder_class(), torch=torch,
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            load_seconds=round(time.time() - t0, 1),
        )
        STATE["kg"] = {k.upper(): v for k, v in STATE["kg"].items()}
        STATE["ready"] = True
    except Exception as e:  # keep the process alive so /health can say why
        STATE["error"] = f"{type(e).__name__}: {e}"
    finally:
        STATE["loading"] = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.environ.get("CELLGEMMA_SKIP_LOAD") != "1":
        threading.Thread(target=load_all, daemon=True).start()
    yield


VERSION = "0.2.0"
app = FastAPI(title="CellGemma API", version=VERSION, lifespan=lifespan)
LIMITER = guard.RateLimiter()
GATE = guard.QueueGate()


@app.middleware("http")
async def cors(request: Request, call_next):
    """Browser access. Any site by default; set CELLGEMMA_CORS to a list of sites to allow only those."""
    origin = request.headers.get("origin")
    allowed = guard.cors_origins()
    ok = bool(origin) and ("*" in allowed or origin.rstrip("/") in allowed)
    head = {}
    if ok:
        head = {"Access-Control-Allow-Origin": "*" if "*" in allowed else origin, "Vary": "Origin"}
    if request.method == "OPTIONS" and "access-control-request-method" in request.headers:
        if ok:
            head.update({"Access-Control-Allow-Methods": "GET, POST, OPTIONS", "Access-Control-Allow-Headers": request.headers.get("access-control-request-headers", "*") or "*", "Access-Control-Max-Age": "600"})
        return Response(status_code=204, headers=head)
    res = await call_next(request)
    res.headers.update(head)
    return res


def require_key(request: Request):
    if not guard.key_ok(request.headers.get("authorization"), guard.api_key()):
        raise HTTPException(401, "This server needs an access key. Add it on the Connect screen.", headers={"WWW-Authenticate": "Bearer"})


def _visitor(request: Request) -> str:
    return guard.client_ip(request.headers, request.client.host if request.client else None)


def _rate_limit(request: Request, bucket: str):
    ok, wait = LIMITER.allow(f"{bucket}:{_visitor(request)}", guard.rate_per_min())
    if not ok:
        raise HTTPException(429, f"Too many requests. Try again in {wait} seconds.", headers={"Retry-After": str(wait)})


def _need_ready():
    if STATE["error"]:
        raise HTTPException(503, f"model failed to load: {STATE['error']}")
    if not STATE["ready"]:
        raise HTTPException(503, "model is still loading")


def get_decoder(name: str):
    if name not in core.DATASET_KIND:
        raise HTTPException(404, f"unknown dataset {name!r}")
    cache = STATE["decoders"]
    if name not in cache:
        import safetensors.torch
        from huggingface_hub import hf_hub_download

        cfg = _load_json(f"decoders/{name}/config.json")
        dec = STATE["decoder_cls"](cfg["input_dim"], cfg["hidden_dims"])
        dec.load_state_dict(safetensors.torch.load_file(hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")))
        cache[name] = (dec.eval(), _load_json(f"decoders/{name}/mean_delta_global.json"))
    return cache[name]


# ---------------------------------------------------------------- schemas

class Perturbation(BaseModel):
    kind: Literal["drug", "gene", "cytokine", "clinical"]
    name: Optional[str] = Field(None, max_length=120)
    smiles: Optional[str] = Field(None, max_length=600)
    concentration: Optional[str] = Field(None, max_length=40)
    genes: Optional[list[str]] = Field(None, max_length=4)
    gene: Optional[str] = Field(None, max_length=30)
    text: Optional[str] = Field(None, max_length=300)


class PredictRequest(BaseModel):
    dataset: str
    perturbation: Perturbation
    cell_idx: int = Field(0, ge=0)
    temperature: float = Field(0.7, ge=0.05, le=1.5)
    max_new_tokens: int = Field(1024, ge=16, le=8192)
    seed: Optional[int] = Field(None, ge=0, le=2**31 - 1)
    top_n: int = Field(12, ge=1, le=50)
    include_prompt: bool = False
    include_changes: bool = False


# ---------------------------------------------------------------- routes

@app.get("/health")
def health():
    return {
        "ok": STATE["ready"], "loading": STATE["loading"], "error": STATE["error"], "model": MODEL_ID,
        "device": STATE.get("device"), "gpu": STATE.get("gpu"), "dtype": STATE.get("dtype"),
        "load_seconds": STATE.get("load_seconds"), "uptime_seconds": round(time.time() - STATE["started"], 1),
        "calls": STATE["calls"], "errors": STATE["errors"], "notice": NOTICE,
        "server": "cellgemma-api", "version": VERSION,
        "auth_required": bool(guard.api_key()), "share": bool(guard.share_dir()),
        "rate_per_min": guard.rate_per_min(), "max_queue": guard.max_queue(),
    }


@app.get("/datasets", dependencies=[Depends(require_key)])
def datasets():
    _need_ready()
    out = []
    for name, kind in core.DATASET_KIND.items():
        c = STATE["controls"].get(name)
        n = len(c["cells"]) if c else 0
        out.append({"name": name, "kind": kind, "genes": len(c["genes"]) if c else 0, "cells": n, "available": n > 0})
    return {"datasets": out, "notice": NOTICE}


@app.get("/sources", dependencies=[Depends(require_key)])
def data_sources():
    """Live numbers from the public sources behind the model (cached for an hour)."""
    return sources.all_sources()


@app.get("/gene/{symbol}", dependencies=[Depends(require_key)])
def gene(symbol: str):
    """What a gene is called and does, from NCBI Gene through MyGene.info (cached for an hour). Works without the model."""
    sym = symbol.strip().upper()
    if not core.valid_gene_symbol(sym):
        raise HTTPException(status_code=422, detail=f"'{symbol}' does not look like a gene name.")
    try:
        card = sources.gene_card(sym)
    except Exception:
        raise HTTPException(status_code=503, detail="The public gene source could not be reached. Try again in a moment.")
    if card is None:
        raise HTTPException(status_code=404, detail=f"No gene called {sym} was found.")
    return card


@app.get("/genes", dependencies=[Depends(require_key)])
def genes(q: str = "", limit: int = 25):
    """Genes that have a knowledge-graph sentence (needed for gene and cytokine perturbations)."""
    _need_ready()
    q = q.strip().upper()
    names = sorted(STATE["kg"])
    hit = [g for g in names if g.startswith(q)] if q else names
    return {"total": len(names), "genes": hit[: max(1, min(limit, 200))]}


@app.post("/predict", dependencies=[Depends(require_key)])
def predict(req: PredictRequest, request: Request):
    _need_ready()
    _rate_limit(request, "predict")
    ds = req.dataset.lower()
    if ds not in core.DATASET_KIND:
        raise HTTPException(404, f"unknown dataset {ds!r}")
    controls = STATE["controls"].get(ds)
    if not controls:
        have = ", ".join(sorted(k for k, v in STATE["controls"].items() if v and v.get("cells")))
        raise HTTPException(404, f"No control cells ship with the model for {ds!r}. Available now: {have}.")
    if req.cell_idx >= len(controls["cells"]):
        raise HTTPException(422, f"cell_idx {req.cell_idx} out of range (0..{len(controls['cells']) - 1})")
    if core.DATASET_KIND[ds] != req.perturbation.kind and not (ds == "tisch" and req.perturbation.kind == "clinical"):
        raise HTTPException(422, f"dataset {ds} is for {core.DATASET_KIND[ds]} perturbations, not {req.perturbation.kind}")

    torch = STATE["torch"]
    decoder, mean_deltas = get_decoder(ds)
    genes_list = [g.upper() for g in controls["genes"]]
    ctrl = np.array(controls["cells"][req.cell_idx]["expression"], dtype=np.float32)
    try:
        baseline = core.mean_shift_baseline(ctrl, genes_list, mean_deltas)
        p = req.perturbation
        text = core.perturbation_text(
            p.kind, name=p.name, smiles=p.smiles, concentration=p.concentration,
            genes=p.genes, gene=p.gene, text=p.text, kg=STATE["kg"],
        )
        prompt = core.build_prompt(text, genes_list, ctrl, baseline)
    except core.PromptError as e:
        raise HTTPException(422, str(e))

    tok, model = STATE["tok"], STATE["model"]
    inputs = tok(core.wrap_turn(prompt), return_tensors="pt", add_special_tokens=False).to(model.device)
    n_in = int(inputs["input_ids"].shape[1])
    if n_in > 15500:
        raise HTTPException(422, f"prompt is {n_in} tokens, over the 16K context")
    eot = tok.convert_tokens_to_ids("<turn|>")

    if not GATE.enter(guard.max_queue()):
        raise HTTPException(429, "The model is busy with other runs. Try again in a minute.", headers={"Retry-After": "30"})
    STATE["calls"] += 1
    t0 = time.time()
    try:
        with GEN_LOCK:
            if req.seed is not None:
                torch.manual_seed(req.seed)
            t1 = time.time()
            with torch.no_grad():
                out = model.generate(
                    **inputs, max_new_tokens=req.max_new_tokens, do_sample=True, temperature=req.temperature,
                    pad_token_id=tok.pad_token_id, eos_token_id=[tok.eos_token_id, eot],
                )
            gen_s = time.time() - t1
    except Exception as e:
        STATE["errors"] += 1
        raise HTTPException(500, f"generation failed: {type(e).__name__}: {e}")
    finally:
        GATE.leave()

    new_ids = out[0, n_in:]
    text_out = tok.decode(new_ids, skip_special_tokens=True).strip()
    pred, lfc, up, down = core.reconstruct(text_out, genes_list, ctrl, baseline, decoder)
    n_out = int(new_ids.shape[0])
    stopped = bool(n_out and int(new_ids[-1]) in (eot, tok.eos_token_id))
    cell = controls["cells"][req.cell_idx]
    resp = {
        "control": {"cell_id": cell.get("cell_id"), "top_genes": core.top_genes(ctrl, genes_list, 8).split(), "n_expressed": int((ctrl > 0).sum())},
        "model": MODEL_ID, "dataset": ds, "kind": req.perturbation.kind, "cell_idx": req.cell_idx,
        "perturbation_text": text, "prompt_tokens": n_in, "new_tokens": n_out,
        "seconds": {"generate": round(gen_s, 2), "total": round(time.time() - t0, 2)},
        "tokens_per_second": round(n_out / gen_s, 1) if gen_s > 0 else None,
        "stopped_on_end_token": stopped, "truncated": not stopped,
        "text": text_out, "up": up, "down": down,
        "n_up": len(up), "n_down": len(down), "genes_in_dataset": len(genes_list),
        "top_changes": core.top_changes(lfc, genes_list, req.top_n),
        "lfc_stats": {"mean_abs": round(float(np.abs(lfc).mean()), 5), "max": round(float(lfc.max()), 4), "min": round(float(lfc.min()), 4)},
        "sampling": {"temperature": req.temperature, "seed": req.seed, "max_new_tokens": req.max_new_tokens},
        "notice": NOTICE,
    }
    if req.include_prompt:
        resp["prompt"] = prompt
    if req.include_changes:
        resp["changes"] = core.gene_changes(lfc, genes_list, up, down)
    return resp


class ShareRequest(BaseModel):
    consent: bool = False
    run: dict
    note: Optional[str] = Field(None, max_length=guard.SHARE_NOTE_MAX)


@app.post("/share", dependencies=[Depends(require_key)])
def share(req: ShareRequest, request: Request):
    """A visitor chooses to send one run to the people who run this server. Off unless CELLGEMMA_SHARE_DIR is set."""
    directory = guard.share_dir()
    if not directory:
        raise HTTPException(404, "This server does not collect shared runs.")
    if req.consent is not True:
        raise HTTPException(403, "Sharing needs a clear yes. Nothing was saved.")
    if int(request.headers.get("content-length") or 0) > guard.SHARE_BODY_MAX:
        raise HTTPException(413, "That run is too large to share.")
    _rate_limit(request, "share")
    try:
        guard.save_share(directory, {"run": req.run, "note": req.note})
    except ValueError as e:
        raise HTTPException(413, str(e))
    except OSError:
        raise HTTPException(503, "The server could not save the run.")
    return {"saved": True, "stored": "the run and your note only; no address or account"}
